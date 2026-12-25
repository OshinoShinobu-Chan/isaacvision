#pragma once

// Included after windows.h and reshade.hpp. The host installs this before its
// present callback and calls begin/finish only for its selected swapchain.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ivtrace {
namespace detail {
namespace api = reshade::api;
using Event = reshade::addon_event;

constexpr size_t trace_capacity = 256 * 1024;
constexpr size_t header_size = 20;
constexpr size_t record_header_size = 4;
constexpr uint32_t array_limit = 64;
constexpr uint32_t constant_limit = 64;
constexpr uint32_t unknown_id = UINT32_MAX;
constexpr size_t alias_count = 4096;

// Wire layout and coverage limits are documented in isaacvision/capture/trace.py.
enum class Record : uint16_t {
    draw = 1, draw_indexed, targets, viewports, pipeline, dynamic_states,
    descriptors, constants, vertex_buffers, index_buffer, buffer_alloc,
    buffer_update, buffer_map, resource_view, indirect,
};

enum class Object : uint16_t { resource, view, pipeline, layout, sampler };

struct Alias {
    uint64_t key;
    uint32_t id;
    uint16_t epoch;
    Object type;
};

struct PresentScope {
    uint64_t swapchain;
    uint64_t command_list;
    uint64_t device;
};

struct State {
    PresentScope latest;
    PresentScope armed;
    bool collecting;
    bool ready;
    bool truncated;
    bool full;
    uint16_t epoch;
    uint32_t next_id;
    uint32_t records;
    uint32_t draws;
    size_t used;
    Alias aliases[alias_count];
    uint8_t bytes[trace_capacity];
};

inline thread_local State state{};

// Internal comparison token only; only sequential aliases go on the wire.
inline uint64_t token(uint64_t value) noexcept {
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

inline uint64_t token(const void *pointer) noexcept {
    return token(reinterpret_cast<uintptr_t>(pointer));
}

inline Alias *find_alias(uint64_t handle, Object type) noexcept {
    const uint64_t key = token(handle);
    size_t slot = static_cast<size_t>(key) & (alias_count - 1);
    for (size_t probe = 0; probe < 32; ++probe) {
        Alias &alias = state.aliases[slot];
        if (alias.epoch != state.epoch || (alias.key == key && alias.type == type))
            return &alias;
        slot = (slot + 1) & (alias_count - 1);
    }
    return nullptr;
}

inline uint32_t id(uint64_t handle, Object type) noexcept {
    if (handle == 0)
        return 0;
    const auto alias = find_alias(handle, type);
    if (alias == nullptr) {
        state.truncated = true;
        return unknown_id;
    }
    if (alias->epoch != state.epoch || alias->id == 0)
        *alias = {token(handle), ++state.next_id, state.epoch, type};
    return alias->id;
}

inline void retire(uint64_t handle, Object type) noexcept {
    const auto alias = find_alias(handle, type);
    if (alias != nullptr && alias->epoch == state.epoch)
        alias->id = 0;
}

// Windows x86 uses little-endian scalar representations; write fields one by one
// so no SDK struct padding (nor any pointer/handle) enters the trace.
template <typename T>
inline void put(uint8_t *&out, T value) noexcept {
    std::memcpy(out, &value, sizeof(value));
    out += sizeof(value);
}

template <typename... T>
inline void fields(uint8_t *&out, T... values) noexcept {
    (put(out, values), ...);
}

inline uint8_t *record(Record kind, uint16_t size) noexcept {
    if (state.full)
        return nullptr;
    if (state.used + record_header_size + size > trace_capacity) {
        state.truncated = state.full = true;
        return nullptr;
    }
    auto out = state.bytes + state.used;
    fields(out, static_cast<uint16_t>(kind), size);
    state.used += record_header_size + size;
    ++state.records;
    return out;
}

inline bool matches(api::command_list *commands) noexcept {
    return state.collecting && state.armed.command_list == token(commands);
}

inline bool matches(api::device *device) noexcept {
    return state.collecting && state.armed.device == token(device);
}

inline uint32_t bounded(uint32_t count, uint32_t limit = array_limit) noexcept {
    if (count <= limit)
        return count;
    state.truncated = true;
    return limit;
}

inline void close_interval(PresentScope presented) noexcept {
    state.latest = presented;
    state.ready = state.collecting && presented.swapchain == state.armed.swapchain &&
        presented.command_list == state.armed.command_list && presented.device == state.armed.device;
    // Also invalidate the interval on an intervening same-thread presentation.
    state.collecting = false;
}

inline void on_present(api::command_queue *queue, api::swapchain *swapchain,
                       const api::rect *, const api::rect *, uint32_t, const api::rect *) noexcept {
    const auto device = queue != nullptr ? queue->get_device() : nullptr;
    PresentScope presented{};
    if (device != nullptr && swapchain != nullptr && device->get_api() == api::device_api::opengl)
        presented = {token(swapchain), token(queue->get_immediate_command_list()), token(device)};
    close_interval(presented);
}

inline bool on_draw(api::command_list *commands, uint32_t vertices, uint32_t instances,
                    uint32_t first_vertex, uint32_t first_instance) noexcept {
    if (matches(commands)) {
        if (state.draws != UINT32_MAX)
            ++state.draws;
        if (auto out = record(Record::draw, 16))
            fields(out, vertices, instances, first_vertex, first_instance);
    }
    return false;
}

inline bool on_draw_indexed(api::command_list *commands, uint32_t indices, uint32_t instances,
                            uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) noexcept {
    if (matches(commands)) {
        if (state.draws != UINT32_MAX)
            ++state.draws;
        if (auto out = record(Record::draw_indexed, 20))
            fields(out, indices, instances, first_index, vertex_offset, first_instance);
    }
    return false;
}

inline bool on_indirect(api::command_list *commands, api::indirect_command type,
                        api::resource buffer, uint64_t offset, uint32_t count, uint32_t stride) noexcept {
    // Only buffer-backed draw requests: do not interpret a CPU command address.
    if (matches(commands) && buffer.handle != 0 &&
        (type == api::indirect_command::draw || type == api::indirect_command::draw_indexed)) {
        if (auto out = record(Record::indirect, 24))
            fields(out, static_cast<uint32_t>(type), id(buffer.handle, Object::resource), offset, count, stride);
    }
    return false;
}

inline void on_targets(api::command_list *commands, uint32_t count,
                       const api::resource_view *colors, api::resource_view depth) noexcept {
    if (!matches(commands))
        return;
    if (count != 0 && colors == nullptr) {
        state.truncated = true;
        return;
    }
    const auto n = bounded(count);
    if (auto out = record(Record::targets, static_cast<uint16_t>(8 + 4 * n))) {
        fields(out, count, id(depth.handle, Object::view));
        for (uint32_t i = 0; i < n; ++i)
            put(out, id(colors[i].handle, Object::view));
    }
}

inline void on_viewports(api::command_list *commands, uint32_t first, uint32_t count,
                         const api::viewport *viewports) noexcept {
    if (!matches(commands) || count == 0)
        return;
    if (viewports == nullptr) {
        state.truncated = true;
        return;
    }
    const auto n = bounded(count);
    if (auto out = record(Record::viewports, static_cast<uint16_t>(8 + 24 * n))) {
        fields(out, first, count);
        for (uint32_t i = 0; i < n; ++i) {
            const auto &v = viewports[i];
            fields(out, v.x, v.y, v.width, v.height, v.min_depth, v.max_depth);
        }
    }
}

inline void on_pipeline(api::command_list *commands, api::pipeline_stage stages,
                        api::pipeline pipeline) noexcept {
    if (matches(commands)) {
        if (auto out = record(Record::pipeline, 8))
            fields(out, static_cast<uint32_t>(stages), id(pipeline.handle, Object::pipeline));
    }
}

inline void on_dynamic_states(api::command_list *commands, uint32_t count,
                              const api::dynamic_state *states, const uint32_t *values) noexcept {
    if (!matches(commands) || count == 0)
        return;
    if (states == nullptr || values == nullptr) {
        state.truncated = true;
        return;
    }
    const auto n = bounded(count);
    if (auto out = record(Record::dynamic_states, static_cast<uint16_t>(4 + 8 * n))) {
        put(out, count);
        for (uint32_t i = 0; i < n; ++i)
            fields(out, static_cast<uint32_t>(states[i]), values[i]);
    }
}

inline void on_descriptors(api::command_list *commands, api::shader_stage stages,
                           api::pipeline_layout layout, uint32_t param,
                           const api::descriptor_table_update &update) noexcept {
    if (!matches(commands) || update.count == 0)
        return;
    if (update.descriptors == nullptr) {
        state.truncated = true;
        return;
    }
    using Type = api::descriptor_type;
    const auto type = update.type;
    const bool buffers = type == Type::constant_buffer || type == Type::shader_storage_buffer ||
        type == Type::constant_buffer_with_dynamic_offset || type == Type::shader_storage_buffer_with_dynamic_offset;
    const auto n = bounded(update.count);
    const uint32_t item_size = buffers ? 20 : (type == Type::sampler_with_resource_view ? 8 : 4);
    if (static_cast<uint32_t>(type) > static_cast<uint32_t>(Type::acceleration_structure)) {
        state.truncated = true;
        return;
    }
    if (auto out = record(Record::descriptors, static_cast<uint16_t>(28 + item_size * n))) {
        fields(out, static_cast<uint32_t>(stages), id(layout.handle, Object::layout),
               param, static_cast<uint32_t>(type), update.binding, update.array_offset, update.count);
        for (uint32_t i = 0; i < n; ++i) {
            if (buffers) {
                const auto &range = static_cast<const api::buffer_range *>(update.descriptors)[i];
                const auto buffer = range.buffer.handle;
                fields(out, id(buffer, Object::resource),
                       buffer != 0 ? range.offset : uint64_t{0}, buffer != 0 ? range.size : uint64_t{0});
            } else if (type == Type::sampler_with_resource_view) {
                const auto &pair = static_cast<const api::sampler_with_resource_view *>(update.descriptors)[i];
                fields(out, id(pair.view.handle, Object::view), id(pair.sampler.handle, Object::sampler));
            } else if (type == Type::sampler) {
                put(out, id(static_cast<const api::sampler *>(update.descriptors)[i].handle, Object::sampler));
            } else {
                put(out, id(static_cast<const api::resource_view *>(update.descriptors)[i].handle, Object::view));
            }
        }
    }
}

inline void on_constants(api::command_list *commands, api::shader_stage stages,
                         api::pipeline_layout layout, uint32_t param, uint32_t first,
                         uint32_t count, const void *values) noexcept {
    if (!matches(commands) || count == 0)
        return;
    if (values == nullptr) {
        state.truncated = true;
        return;
    }
    if (auto out = record(Record::constants, 28)) {
        // The SDK supplies count initialized 32-bit values, unlike buffer allocations
        // and mappings. Publish only a bounded FNV-1a change fingerprint.
        const size_t bytes = 4 * bounded(count, constant_limit);
        uint64_t digest = UINT64_C(14695981039346656037);
        const auto data = static_cast<const unsigned char *>(values);
        for (size_t i = 0; i < bytes; ++i)
            digest = (digest ^ data[i]) * UINT64_C(1099511628211);
        fields(out, static_cast<uint32_t>(stages), id(layout.handle, Object::layout), param, first, count, digest);
    }
}

inline void on_vertex_buffers(api::command_list *commands, uint32_t first, uint32_t count,
                              const api::resource *buffers, const uint64_t *offsets,
                              const uint32_t *strides) noexcept {
    if (!matches(commands) || count == 0)
        return;
    if (buffers == nullptr) {
        state.truncated = true;
        return;
    }
    const auto n = bounded(count);
    if (auto out = record(Record::vertex_buffers, static_cast<uint16_t>(8 + 16 * n))) {
        fields(out, first, count);
        for (uint32_t i = 0; i < n; ++i) {
            const auto buffer = buffers[i].handle;
            // An unbound slot may lack offset/stride storage.
            fields(out, id(buffer, Object::resource),
                   buffer != 0 && offsets != nullptr ? offsets[i] : (buffer == 0 ? uint64_t{0} : UINT64_MAX),
                   buffer != 0 && strides != nullptr ? strides[i] : (buffer == 0 ? uint32_t{0} : UINT32_MAX));
        }
    }
}

inline void on_index_buffer(api::command_list *commands, api::resource buffer,
                            uint64_t offset, uint32_t index_size) noexcept {
    if (matches(commands)) {
        if (auto out = record(Record::index_buffer, 16))
            fields(out, id(buffer.handle, Object::resource), buffer.handle != 0 ? offset : uint64_t{0}, index_size);
    }
}

inline void on_init_resource(api::device *device, const api::resource_desc &desc,
                             const api::subresource_data *initial_data, api::resource_usage,
                             api::resource resource) noexcept {
    if (matches(device) && desc.type == api::resource_type::buffer && resource.handle != 0) {
        if (auto out = record(Record::buffer_alloc, 16))
            fields(out, id(resource.handle, Object::resource), desc.buffer.size, uint32_t(initial_data != nullptr));
    }
}

inline bool on_update_buffer(api::device *device, const void *, api::resource buffer,
                             uint64_t offset, uint64_t size) noexcept {
    if (matches(device) && buffer.handle != 0) {
        if (auto out = record(Record::buffer_update, 20))
            fields(out, id(buffer.handle, Object::resource), offset, size);
    }
    return false;
}

inline void on_map_buffer(api::device *device, api::resource buffer, uint64_t offset,
                          uint64_t size, api::map_access access, void **data) noexcept {
    if (matches(device) && buffer.handle != 0 && data != nullptr && *data != nullptr &&
        (access == api::map_access::write_only || access == api::map_access::read_write ||
         access == api::map_access::write_discard)) {
        if (auto out = record(Record::buffer_map, 24))
            fields(out, id(buffer.handle, Object::resource), offset, size, static_cast<uint32_t>(access));
    }
}

inline void on_init_view(api::device *device, api::resource resource, api::resource_usage usage,
                         const api::resource_view_desc &, api::resource_view view) noexcept {
    if (matches(device) && view.handle != 0) {
        if (auto out = record(Record::resource_view, 12))
            fields(out, id(view.handle, Object::view), id(resource.handle, Object::resource),
                   static_cast<uint32_t>(usage));
    }
}

template <Object kind, typename Handle>
inline void on_destroy(api::device *device, Handle handle) noexcept {
    if (matches(device) && handle.handle != 0)
        retire(handle.handle, kind);
}
} // namespace detail

inline void begin(bool enabled) noexcept {
    using namespace detail;
    state.ready = false;
    state.armed = state.latest;
    state.collecting = enabled && state.armed.command_list != 0;
    if (!state.collecting)
        return;
    if (++state.epoch == 0) {
        std::memset(state.aliases, 0, sizeof(state.aliases));
        state.epoch = 1;
    }
    state.truncated = state.full = false;
    state.next_id = state.records = state.draws = 0;
    state.used = header_size;
}

inline bool ready() noexcept { return detail::state.ready; }

inline size_t finish(void *dst, size_t capacity) noexcept {
    using namespace detail;
    state.collecting = false;
    const bool ready = state.ready;
    state.ready = false;
    if (!ready || dst == nullptr || capacity < header_size)
        return 0;

    size_t used = state.used;
    uint32_t records = state.records;
    if (used > capacity) {
        // Keep the largest whole-record prefix the caller can receive.
        state.truncated = true;
        used = header_size;
        records = 0;
        while (used + record_header_size <= capacity) {
            uint16_t payload_size;
            std::memcpy(&payload_size, state.bytes + used + 2, sizeof(payload_size));
            const size_t next = used + record_header_size + payload_size;
            if (next > capacity)
                break;
            used = next;
            ++records;
        }
    }
    auto out = static_cast<uint8_t *>(dst);
    std::memcpy(out, "IVT1", 4);
    out += 4;
    fields(out, uint32_t(state.truncated), static_cast<uint32_t>(used), records, state.draws);
    std::memcpy(out, state.bytes + header_size, used - header_size);
    return used;
}

namespace detail {
template <bool Install, Event event>
inline void subscribe(typename reshade::addon_event_traits<event>::decl callback) {
    if constexpr (Install)
        reshade::register_event<event>(callback);
    else
        reshade::unregister_event<event>(callback);
}

template <bool Install>
inline void subscribe_all() {
    subscribe<Install, Event::present>(on_present);
    subscribe<Install, Event::draw>(on_draw);
    subscribe<Install, Event::draw_indexed>(on_draw_indexed);
    subscribe<Install, Event::draw_or_dispatch_indirect>(on_indirect);
    subscribe<Install, Event::bind_render_targets_and_depth_stencil>(on_targets);
    subscribe<Install, Event::bind_viewports>(on_viewports);
    // ReShade reconstructs VAOs and all attribute bindings on dirty draws
    // even while the observer is paused if these input callbacks are present.
    // Keep the diagnostic wire reader compatible, but avoid those queries.
    subscribe<Install, Event::bind_pipeline_states>(on_dynamic_states);
    subscribe<Install, Event::push_descriptors>(on_descriptors);
    subscribe<Install, Event::push_constants>(on_constants);
    subscribe<Install, Event::init_resource>(on_init_resource);
    subscribe<Install, Event::update_buffer_region>(on_update_buffer);
    subscribe<Install, Event::map_buffer_region>(on_map_buffer);
    subscribe<Install, Event::init_resource_view>(on_init_view);
    subscribe<Install, Event::destroy_resource>(on_destroy<Object::resource, api::resource>);
    subscribe<Install, Event::destroy_resource_view>(on_destroy<Object::view, api::resource_view>);
    subscribe<Install, Event::destroy_pipeline>(on_destroy<Object::pipeline, api::pipeline>);
    subscribe<Install, Event::destroy_sampler>(on_destroy<Object::sampler, api::sampler>);
}
} // namespace detail

inline void install() { detail::subscribe_all<true>(); }
inline void uninstall() {
    begin(false);
    detail::subscribe_all<false>();
}
} // namespace ivtrace
