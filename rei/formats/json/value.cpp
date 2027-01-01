#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/detail/enum_text.hpp"
#include "rei/formats/json.hpp"
#include "rei/formats/json/detail.hpp"

namespace rei::formats::json {
    namespace detail {
        namespace {
            constexpr auto smallest_capacity = 8uz;
            constexpr auto longest_chain = 64uz;
            constexpr auto building = std::uint64_t{8};
            constexpr auto ready = building + 1;

            struct extent {
                std::size_t slots{};
                std::size_t text{};
            };

            struct pending {
                const node* next;
                const node* last;
            };

            auto is_container(const node& held) noexcept -> bool {
                return kind_of(held) >= kind::array;
            }

            auto is_borrowed(const node& held) noexcept -> bool {
                if (kind_of(held) == kind::string) {
                    return (held.meta & (inline_bit | owner_bit)) == 0;
                }

                if (!is_container(held)) {
                    return false;
                }

                return (held.meta & tethered_bit) != 0 || (!is_owner(held) && held.slots != nullptr);
            }

            auto is_pristine(const node& held) noexcept -> bool {
                if (!is_owner(held)) {
                    return false;
                }

                const auto* owned = header_of(held).owned;
                return !is_loose(held) && owned != nullptr && !owned->dirty.load(std::memory_order_relaxed);
            }

            auto resize(node& held, std::size_t size) noexcept -> void {
                held.meta = (held.meta & tag_bits) | (static_cast<std::uint64_t>(size) << size_shift);
            }

            auto capacity_of(const node& held) noexcept -> std::size_t {
                return is_owner(held) ? header_of(held).capacity : slot_count(held);
            }

            auto positions_of(const lookup& finder) noexcept -> std::size_t* {
                return reinterpret_cast<std::size_t*>(finder.table + 1);
            }

            auto seek(const node& held, std::string_view key) noexcept
                -> std::optional<std::reference_wrapper<std::size_t>> {
                const auto& finder = lookup_of(held);
                const auto home = std::hash<std::string_view>{}(key);

                for (auto step = 0uz; step < longest_chain; step++) {
                    auto& position = positions_of(finder)[(home + step) & finder.mask];
                    if (position == 0 || text_of(slots_of(held)[(position - 1) * 2]) == key) {
                        return std::ref(position);
                    }
                }

                return std::nullopt;
            }

            auto add_position(const node& held, std::size_t index) noexcept -> void {
                const auto position = seek(held, text_of(slots_of(held)[index * 2]));
                if (position && position->get() == 0) {
                    position->get() = index + 1;
                }
            }

            auto allocate_table(const node& held) noexcept -> bool {
                auto& finder = lookup_of(held);
                const auto length = std::bit_ceil(capacity_of(held));
                auto* block = ::operator new(sizeof(chunk) + (length * sizeof(std::size_t)), std::nothrow);
                if (block == nullptr) {
                    return false;
                }

                finder.table = ::new (block) chunk{.next = nullptr};
                finder.mask = length - 1;

                if (finder.owner != nullptr) {
                    auto& chunks = finder.owner->chunks;
                    finder.table->next = chunks.load(std::memory_order_relaxed);
                    while (!chunks.compare_exchange_weak(finder.table->next, finder.table,
                                                         std::memory_order_relaxed)) {
                    }
                }

                return true;
            }

            auto prepare_index(const node& held) noexcept -> bool {
                auto& finder = lookup_of(held);
                auto state = finder.state.load(std::memory_order_acquire);
                if (state >= building) {
                    return state == ready;
                }

                const auto counted =
                    finder.state.compare_exchange_strong(state, state + 1, std::memory_order_relaxed);
                if (!counted || state + 1 != building) {
                    return false;
                }
                if (finder.table == nullptr && !allocate_table(held)) {
                    finder.state.store(0, std::memory_order_relaxed);
                    return false;
                }

                std::fill_n(positions_of(finder), finder.mask + 1, 0uz);
                for (auto i = size_of(held); i > 0; i--) {
                    add_position(held, i - 1);
                }

                finder.state.store(ready, std::memory_order_release);
                return true;
            }

            auto forget_index(node& held) noexcept -> void {
                if (is_indexed(held)) {
                    lookup_of(held).state.store(0, std::memory_order_relaxed);
                }
            }

            auto free_block(const node& held) noexcept -> void {
                if (!is_indexed(held)) {
                    deallocate(&header_of(held));
                    return;
                }

                auto& finder = lookup_of(held);
                deallocate(finder.table);
                deallocate(&finder);
            }

            auto reserve_slots(node& held, std::size_t wanted) -> void {
                if (is_owner(held) && header_of(held).capacity >= wanted) {
                    return;
                }

                const auto count = slot_count(held);
                const auto tethered = !is_owner(held) && count != 0 ? tethered_bit : 0;
                auto* owned = is_owner(held) ? header_of(held).owned : nullptr;
                const auto leading = lookup_nodes(kind_of(held), wanted);
                auto* block = static_cast<node*>(allocate((leading + 1 + wanted) * sizeof(node)));
                if (leading != 0) {
                    const auto state =
                        is_indexed(held) ? lookup_of(held).state.load(std::memory_order_relaxed) : 0;
                    ::new (static_cast<void*>(block)) lookup{
                        .state = std::min(state, building - 1),
                        .owner = nullptr,
                        .table = nullptr,
                        .mask = 0,
                    };
                    block += leading;
                }
                if (count != 0) {
                    std::memcpy(static_cast<void*>(block + 1), slots_of(held), count * sizeof(node));
                }
                if (is_loose(held)) {
                    free_block(held);
                }

                ::new (static_cast<void*>(block)) header{.owned = owned, .capacity = wanted};
                held.slots = reinterpret_cast<json::value*>(block + 1);
                held.meta &= ~indexed_bit;
                held.meta |= owner_bit | loose_bit | tethered | (leading != 0 ? indexed_bit : 0);
            }

            auto room(node& held, std::size_t extra) -> node* {
                const auto needed = slot_count(held) + extra;
                const auto capacity = capacity_of(held);
                if (needed > capacity || !is_owner(held)) {
                    reserve_slots(held, std::max({needed, capacity * 2, smallest_capacity}));
                }

                return slots_of(held);
            }

            auto measure(const node& root) -> extent {
                if (is_pristine(root)) {
                    const auto& owner = *header_of(root).owned;
                    return {.slots = owner.slots, .text = owner.text};
                }

                extent total{.slots = slot_count(root) + lookup_nodes(kind_of(root), slot_count(root))};
                std::vector<pending> trail{
                    {.next = slots_of(root), .last = slots_of(root) + slot_count(root)},
                };

                while (!trail.empty()) {
                    auto& level = trail.back();
                    if (level.next == level.last) {
                        trail.pop_back();
                        continue;
                    }

                    const auto& item = *level.next;
                    level.next++;

                    if (kind_of(item) == kind::string) {
                        total.text += (item.meta & inline_bit) != 0 ? 0 : size_of(item);
                    } else if (is_container(item) && size_of(item) != 0) {
                        total.slots += slot_count(item) + lookup_nodes(kind_of(item), slot_count(item));
                        trail.push_back({.next = slots_of(item), .last = slots_of(item) + slot_count(item)});
                    }
                }

                return total;
            }

            auto clone_tree(const node& source) -> node {
                if (size_of(source) == 0) {
                    return {.meta = tag(kind_of(source)), .natural = 0};
                }

                const auto total = measure(source);
                const auto space = open_arena(((total.slots + 1) * sizeof(node)) + total.text + text_padding);
                auto* free = reinterpret_cast<node*>(space.low);
                auto* text = reinterpret_cast<char*>(free + 1 + total.slots);
                node* unopened = nullptr;

                const auto lead_in = [&](json::kind kind, std::size_t slots) -> std::uint64_t {
                    if (lookup_nodes(kind, slots) == 0) {
                        return 0;
                    }

                    free[0] = {.meta = tag(kind::null), .slots = reinterpret_cast<json::value*>(unopened)};
                    free[1] = {.meta = tag(kind::null), .natural = 0};
                    unopened = free;
                    free += lookup_nodes(kind, slots);
                    return indexed_bit;
                };

                const auto indexed = lead_in(kind_of(source), slot_count(source));
                ::new (static_cast<void*>(free)) header{.owned = space.owner, .capacity = slot_count(source)};
                free++;
                std::memcpy(static_cast<void*>(free), slots_of(source), slot_count(source) * sizeof(node));

                auto* const first = free;
                free += slot_count(source);

                for (auto* scan = first; scan != free; scan++) {
                    if (kind_of(*scan) == kind::string) {
                        if ((scan->meta & inline_bit) == 0) {
                            std::memcpy(text, scan->text, size_of(*scan));
                            scan->text = text;
                            scan->meta &= ~owner_bit;
                            text += size_of(*scan);
                        }
                    } else if (is_container(*scan)) {
                        const auto count = slot_count(*scan);
                        const auto nested = lead_in(kind_of(*scan), count);
                        if (count != 0) {
                            std::memcpy(static_cast<void*>(free), slots_of(*scan), count * sizeof(node));
                        }

                        scan->slots = count == 0 ? nullptr : reinterpret_cast<json::value*>(free);
                        scan->meta &= ~(owner_bit | loose_bit | tethered_bit | indexed_bit);
                        scan->meta |= nested;
                        free += count;
                    }
                }

                while (unopened != nullptr) {
                    auto* const place = std::exchange(unopened, slots_of(*unopened));
                    ::new (static_cast<void*>(place))
                        lookup{.state = 0, .owner = space.owner, .table = nullptr, .mask = 0};
                }

                space.owner->slots = total.slots;
                space.owner->text = total.text;

                return {
                    .meta = tag(kind_of(source), owner_bit | indexed, size_of(source)),
                    .slots = reinterpret_cast<json::value*>(first),
                };
            }

            auto unreleased(const node& held) noexcept -> node {
                return {
                    .meta = tag(kind_of(held), held.meta & (owner_bit | loose_bit | indexed_bit),
                                is_pristine(held) ? 0 : slot_count(held)),
                    .slots = held.slots,
                };
            }

            auto release_tree(const node& root) noexcept -> void {
                node outer{};
                auto current = unreleased(root);

                while (is_container(current)) {
                    auto* slots = slots_of(current);
                    auto left = size_of(current);
                    while (left != 0 && !is_container(slots[left - 1])) {
                        left--;
                        release(slots[left]);
                    }

                    if (left != 0) {
                        resize(current, left - 1);
                        const auto inner = unreleased(slots[left - 1]);
                        slots[left - 1] = outer;
                        outer = current;
                        current = inner;
                        continue;
                    }

                    const auto emptied = current;
                    current = outer;
                    if (is_container(current)) {
                        outer = slots_of(current)[size_of(current)];
                    }

                    if (!is_owner(emptied)) {
                        continue;
                    }

                    auto* owned = header_of(emptied).owned;
                    if (is_loose(emptied)) {
                        free_block(emptied);
                    }
                    if (owned != nullptr) {
                        close_arena(*owned);
                    }
                }
            }

            auto equal_scalars(const node& lhs, const node& rhs) noexcept -> bool {
                if (kind_of(lhs) != kind_of(rhs)) {
                    return false;
                }

                switch (kind_of(lhs)) {
                case kind::null:
                    return true;
                case kind::boolean:
                    return lhs.natural == rhs.natural;
                case kind::integer:
                    return lhs.natural == rhs.natural && ((lhs.meta ^ rhs.meta) & unsigned_bit) == 0;
                case kind::floating:
                    return lhs.floating == rhs.floating;
                case kind::string:
                    return text_of(lhs) == text_of(rhs);
                default:
                    return false;
                }
            }

            auto same_layout(const node& lhs, const node& rhs) noexcept -> bool {
                struct stretch {
                    const node* next;
                    const node* last;
                    const node* other;
                };

                std::vector<stretch> trail;
                stretch level{.next = &lhs, .last = &lhs + 1, .other = &rhs};

                while (true) {
                    while (level.next != level.last && equal_scalars(*level.next, *level.other)) {
                        level.next++;
                        level.other++;
                    }

                    if (level.next == level.last) {
                        if (trail.empty()) {
                            return true;
                        }

                        level = trail.back();
                        trail.pop_back();
                        continue;
                    }

                    const auto& own = *level.next;
                    const auto& other = *level.other;
                    if (!is_container(own) || kind_of(own) != kind_of(other) ||
                        size_of(own) != size_of(other)) {
                        return false;
                    }

                    level.next++;
                    level.other++;
                    if (level.next != level.last) {
                        trail.push_back(level);
                    }

                    level = {
                        .next = slots_of(own),
                        .last = slots_of(own) + slot_count(own),
                        .other = slots_of(other),
                    };
                }
            }

            auto same_members(const node& lhs, const node& rhs) noexcept -> bool {
                std::vector<std::pair<node, node>> pending;
                const auto compare_later = [&](const node& own, const node& other) -> void {
                    if (!equal_scalars(own, other)) {
                        pending.emplace_back(own, other);
                    }
                };

                compare_later(lhs, rhs);
                while (!pending.empty()) {
                    const auto [own, other] = pending.back();
                    pending.pop_back();
                    if (!is_container(own) || kind_of(own) != kind_of(other)) {
                        return false;
                    }

                    const auto* slots = slots_of(own);
                    const auto* others = slots_of(other);
                    if (kind_of(own) == kind::array) {
                        if (size_of(own) != size_of(other)) {
                            return false;
                        }
                        for (auto i = 0uz; i < size_of(own); i++) {
                            compare_later(slots[i], others[i]);
                        }

                        continue;
                    }

                    for (auto i = 0uz; i < size_of(own); i++) {
                        const auto key = text_of(slots[i * 2]);
                        if (locate(own, key) != i) {
                            continue;
                        }

                        const auto match = locate(other, key);
                        if (!match) {
                            return false;
                        }

                        compare_later(slots[(i * 2) + 1], others[(*match * 2) + 1]);
                    }
                    for (auto i = 0uz; i < size_of(other); i++) {
                        if (!locate(own, text_of(others[i * 2]))) {
                            return false;
                        }
                    }
                }

                return true;
            }
        } // namespace

        auto open_arena(std::size_t bytes) -> region {
            const auto total = (sizeof(chunk) + sizeof(arena) + bytes + 15) & ~15uz;
            auto* base = static_cast<char*>(allocate(total));
            auto* first = ::new (static_cast<void*>(base)) chunk{.next = nullptr};
            auto* owner = ::new (static_cast<void*>(base + sizeof(chunk)))
                arena{.chunks = first, .slots = 0, .text = 0, .dirty = false};

            return {.owner = owner, .low = base + sizeof(chunk) + sizeof(arena), .high = base + total};
        }

        auto extend_arena(arena& owner, std::size_t bytes) -> region {
            const auto total = (sizeof(chunk) + bytes + 15) & ~15uz;
            auto* base = static_cast<char*>(allocate(total));
            auto* next = owner.chunks.load(std::memory_order_relaxed);
            owner.chunks.store(::new (static_cast<void*>(base)) chunk{.next = next},
                               std::memory_order_relaxed);

            return {.owner = &owner, .low = base + sizeof(chunk), .high = base + total};
        }

        auto close_arena(arena& owner) noexcept -> void {
            auto* link = owner.chunks.load(std::memory_order_relaxed);
            while (link != nullptr) {
                auto* next = link->next;
                deallocate(link);
                link = next;
            }
        }

        auto locate(const node& held, std::string_view key) noexcept -> std::optional<std::size_t> {
            if (is_indexed(held) && prepare_index(held)) {
                if (const auto position = seek(held, key)) {
                    return position->get() == 0 ? std::nullopt : std::optional{position->get() - 1};
                }
            }

            const auto* slots = slots_of(held);

            for (auto i = size_of(held); i > 0; i--) {
                if (text_of(slots[(i - 1) * 2]) == key) {
                    return i - 1;
                }
            }

            return std::nullopt;
        }

        auto text_node(std::string_view text) -> node {
            if (text.size() <= inline_capacity) {
                node made{.meta = tag(kind::string, inline_bit, text.size()), .natural = 0};
                std::ranges::copy(text, reinterpret_cast<char*>(&made) + inline_offset);
                return made;
            }

            auto* owned = static_cast<char*>(allocate(text.size() + text_padding));
            std::ranges::fill_n(std::ranges::copy(text, owned).out, text_padding, '\0');
            return {.meta = tag(kind::string, owner_bit, text.size()), .text = owned};
        }

        auto clone(const node& held) -> node {
            if (kind_of(held) == kind::string) {
                if ((held.meta & inline_bit) != 0) {
                    return held;
                }

                auto made = text_node(text_of(held));
                made.meta |= held.meta & plain_bit;
                return made;
            }

            return is_container(held) ? clone_tree(held) : held;
        }

        auto take(node& held) -> node {
            if (is_borrowed(held)) {
                return clone(held);
            }

            const auto taken = held;
            if (is_container(held)) {
                held = {.meta = tag(kind_of(held)), .natural = 0};
            } else if (kind_of(held) == kind::string && (held.meta & inline_bit) == 0) {
                held = {.meta = tag(kind::string, inline_bit), .natural = 0};
            }

            return taken;
        }

        auto release(node& held) noexcept -> void {
            if (kind_of(held) == kind::string) {
                if (is_owner(held)) {
                    deallocate(const_cast<char*>(held.text));
                }
            } else if (is_container(held) && (is_owner(held) || size_of(held) != 0)) {
                release_tree(held);
            }
        }

        auto touch(node& held) noexcept -> void {
            if (is_owner(held) && header_of(held).owned != nullptr) {
                header_of(held).owned->dirty.store(true, std::memory_order_relaxed);
            }
        }

        auto equal(const node& lhs, const node& rhs) noexcept -> bool {
            return same_layout(lhs, rhs) || (is_container(lhs) && same_members(lhs, rhs));
        }
    } // namespace detail

    array::array(std::initializer_list<json::value> items) : array() {
        if (items.size() == 0) {
            return;
        }

        auto* slots = detail::room(m_node, items.size());
        for (const auto& item : items) {
            slots[size()] = detail::clone(detail::access::peek(item));
            detail::resize(m_node, size() + 1);
        }
    }

    auto array::operator=(const array& other) -> array& {
        if (this != &other) {
            const auto made = detail::clone(other.m_node);
            detail::release(m_node);
            m_node = made;
        }

        return *this;
    }

    auto array::operator=(array&& other) noexcept -> array& {
        if (this != &other) {
            const auto taken = detail::take(other.m_node);
            detail::release(m_node);
            m_node = taken;
        }

        return *this;
    }

    auto array::push_back(json::value item) -> json::value& {
        detail::touch(m_node);

        auto* slots = detail::room(m_node, 1);
        const auto count = size();
        slots[count] = detail::take(detail::access::held(item));
        detail::resize(m_node, count + 1);

        return m_node.slots[count];
    }

    auto array::insert(std::size_t index, json::value item) -> json::value& {
        detail::touch(m_node);

        auto* slots = detail::room(m_node, 1);
        const auto count = size();
        std::memmove(static_cast<void*>(slots + index + 1), slots + index,
                     (count - index) * sizeof(detail::node));
        slots[index] = detail::take(detail::access::held(item));
        detail::resize(m_node, count + 1);

        return m_node.slots[index];
    }

    auto array::erase(std::size_t index) noexcept -> void {
        detail::touch(m_node);

        auto* slots = detail::slots_of(m_node);
        const auto count = size();
        detail::release(slots[index]);
        std::memmove(static_cast<void*>(slots + index), slots + index + 1,
                     (count - index - 1) * sizeof(detail::node));
        detail::resize(m_node, count - 1);
    }

    auto array::clear() noexcept -> void {
        detail::touch(m_node);

        auto* slots = detail::slots_of(m_node);
        for (auto i = 0uz; i < size(); i++) {
            detail::release(slots[i]);
        }

        detail::resize(m_node, 0);
    }

    auto array::reserve(std::size_t capacity) -> void {
        detail::touch(m_node);
        detail::reserve_slots(m_node, std::max(capacity, size()));
    }

    object::object(std::initializer_list<object::entry> entries) : object() {
        for (const auto& [key, value] : entries) {
            set(key, value);
        }
    }

    auto object::operator=(const object& other) -> object& {
        if (this != &other) {
            const auto made = detail::clone(other.m_node);
            detail::release(m_node);
            m_node = made;
        }

        return *this;
    }

    auto object::operator=(object&& other) noexcept -> object& {
        if (this != &other) {
            const auto taken = detail::take(other.m_node);
            detail::release(m_node);
            m_node = taken;
        }

        return *this;
    }

    auto object::find(std::string_view key) const noexcept
        -> std::optional<std::reference_wrapper<const json::value>> {
        const auto found = detail::locate(m_node, key);
        return found ? std::optional{std::cref(m_node.slots[(*found * 2) + 1])} : std::nullopt;
    }

    auto object::find(std::string_view key) noexcept -> std::optional<std::reference_wrapper<json::value>> {
        detail::touch(m_node);

        const auto found = detail::locate(m_node, key);
        return found ? std::optional{std::ref(m_node.slots[(*found * 2) + 1])} : std::nullopt;
    }

    auto object::set(std::string_view key, json::value item) -> json::value& {
        detail::touch(m_node);

        if (const auto found = detail::locate(m_node, key)) {
            auto& slot = detail::slots_of(m_node)[(*found * 2) + 1];
            detail::release(slot);
            slot = detail::take(detail::access::held(item));
            return m_node.slots[(*found * 2) + 1];
        }

        json::value name{key};
        auto* slots = detail::room(m_node, 2);
        const auto count = size();
        slots[count * 2] = detail::take(detail::access::held(name));
        slots[(count * 2) + 1] = detail::take(detail::access::held(item));
        detail::resize(m_node, count + 1);
        if (detail::is_indexed(m_node) &&
            detail::lookup_of(m_node).state.load(std::memory_order_relaxed) == detail::ready) {
            detail::add_position(m_node, count);
        }

        return m_node.slots[(count * 2) + 1];
    }

    auto object::remove(std::string_view key) noexcept -> bool {
        detail::touch(m_node);

        auto* slots = detail::slots_of(m_node);
        const auto count = size();

        for (auto i = 0uz; i < count; i++) {
            if (detail::text_of(slots[i * 2]) == key) {
                slots[(i * 2) + 1].meta |= detail::doomed_bit;
            }
        }

        auto kept = 0uz;
        for (auto i = 0uz; i < count; i++) {
            auto& name = slots[i * 2];
            auto& held = slots[(i * 2) + 1];

            if ((held.meta & detail::doomed_bit) != 0) {
                held.meta &= ~detail::doomed_bit;
                detail::release(name);
                detail::release(held);
                continue;
            }

            slots[kept * 2] = name;
            slots[(kept * 2) + 1] = held;
            kept++;
        }

        if (kept == count) {
            return false;
        }

        detail::resize(m_node, kept);
        detail::forget_index(m_node);
        return true;
    }

    auto object::clear() noexcept -> void {
        detail::touch(m_node);

        auto* slots = detail::slots_of(m_node);
        for (auto i = 0uz; i < size() * 2; i++) {
            detail::release(slots[i]);
        }

        detail::resize(m_node, 0);
        detail::forget_index(m_node);
    }

    auto object::reserve(std::size_t capacity) -> void {
        detail::touch(m_node);
        detail::reserve_slots(m_node, std::max(capacity, size()) * 2);
    }

    auto value::operator=(const value& other) -> value& {
        if (this != &other) {
            *this = value{other};
        }

        return *this;
    }

    auto value::operator=(value&& other) noexcept -> value& {
        if (this != &other) {
            const auto taken = other._owns() ? detail::take(other._held()) : other.m_plain.node;
            if (_owns()) {
                detail::release(_held());
            }

            _hold(taken);
        }

        return *this;
    }
} // namespace rei::formats::json

template auto rei::core::detail::enum_text(rei::formats::json::kind value) -> std::string;
