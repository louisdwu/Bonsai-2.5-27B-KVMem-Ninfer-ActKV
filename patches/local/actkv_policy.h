#pragma once

// CPU-only policy helpers. This experimental port is deliberately independent
// of the older reference backend's selector and CUDA implementation.
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

struct ActkvQueryRegion {
    bool human = false;
    bool assistant = false;
    std::size_t begin = 0;
    std::size_t end = 0;
};

// A new human task supersedes old actions. Within a tool loop, prefer the
// newest assistant's proven rendered content/call; observations are never Q.
// If that action was omitted by the template, fall back to the current human
// task rather than silently using an older action.
inline std::optional<std::size_t> actkv_query_index(
    std::span<const ActkvQueryRegion> regions, std::size_t rendered_bytes) {
    bool saw_assistant = false;
    for (std::size_t i = regions.size(); i > 0; --i) {
        const auto& region = regions[i - 1];
        const bool usable = region.begin < region.end && region.end <= rendered_bytes;
        if (region.human) return usable ? std::optional<std::size_t>(i - 1) : std::nullopt;
        if (region.assistant && !saw_assistant) {
            saw_assistant = true;
            if (usable) return i - 1;
        }
    }
    return std::nullopt;
}

// Protect all published instruction/task tokens as native pages. In contrast
// to the reference's quarter-budget cap, this never silently truncates them.
inline std::uint32_t actkv_sink_blocks(std::uint32_t configured_blocks,
    std::uint32_t pinned_tokens, std::uint32_t available_blocks) noexcept {
    const auto pinned = (std::uint64_t(pinned_tokens) + 63U) / 64U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(available_blocks,
        std::max<std::uint64_t>(configured_blocks, pinned)));
}

inline void validate_actkv_mandatory(std::size_t mandatory_blocks,
    std::uint32_t selected_blocks) {
    if (mandatory_blocks > selected_blocks)
        throw std::invalid_argument(
            "ActKV instruction/task, recent and image pages exceed --kvmem-budget; "
            "increase the selection budget or shorten the protected task (no silent truncation)");
}

struct ActkvSinkResolution {
    std::uint32_t sink_blocks = 0;
    bool task_fallback = false;
};

// Counts unique mandatory blocks across [0, sink_blocks), sorted-unique media_pages,
// and [available_blocks - recent_blocks, available_blocks).
inline std::uint32_t actkv_mandatory_block_count(
    std::uint32_t sink_blocks,
    std::uint32_t available_blocks,
    std::uint32_t recent_blocks,
    std::span<const std::uint32_t> media_pages = {}) noexcept {
    if (available_blocks == 0) return 0;
    const std::uint32_t clamped_sink = std::min(sink_blocks, available_blocks);
    const std::uint32_t clamped_recent = std::min(recent_blocks, available_blocks);
    const std::uint32_t recent_begin = available_blocks - clamped_recent;
    if (clamped_sink >= recent_begin) return available_blocks;
    std::uint32_t count = clamped_sink + clamped_recent;
    std::uint32_t prev = std::numeric_limits<std::uint32_t>::max();
    for (const auto id : media_pages) {
        if (id >= clamped_sink && id < recent_begin && id != prev) {
            ++count;
            prev = id;
        }
    }
    return std::min(count, available_blocks);
}

// Protects the full pinned_prefix_tokens (System/Developer + first User) whenever it fits
// alongside recent_blocks and media_pages within budget_blocks.
// If an oversized first User prompt (e.g. auto-compaction or huge single-turn input)
// causes the full task prefix to exceed the budget room, falls back to protecting at most
// the System/Developer prefix (up to half of non-recent/non-media room, or room/4) so
// KVMem dynamic retrieval can cover the rest without rejecting or crashing.
inline ActkvSinkResolution actkv_resolve_sink_blocks(
    std::uint32_t configured_blocks,
    std::uint32_t pinned_prefix_tokens,
    std::uint32_t pinned_system_tokens,
    std::uint32_t available_blocks,
    std::uint32_t budget_blocks,
    std::uint32_t recent_blocks,
    std::span<const std::uint32_t> media_pages = {}) noexcept {
    if (available_blocks == 0) return {0, false};
    const std::uint32_t full_sink =
        actkv_sink_blocks(configured_blocks, pinned_prefix_tokens, available_blocks);
    const std::uint32_t effective_budget = std::min(available_blocks, budget_blocks);
    if (actkv_mandatory_block_count(full_sink, available_blocks, recent_blocks, media_pages) <=
        effective_budget) {
        return {full_sink, false};
    }

    const std::uint32_t base_sink = std::min(configured_blocks, available_blocks);
    if (full_sink <= base_sink) return {full_sink, false};

    const std::uint32_t base_mandatory =
        actkv_mandatory_block_count(base_sink, available_blocks, recent_blocks, media_pages);
    if (base_mandatory > effective_budget) {
        return {base_sink, false};
    }

    const std::uint32_t clamped_recent = std::min(recent_blocks, available_blocks);
    const std::uint32_t fixed_non_sink =
        base_mandatory > base_sink ? base_mandatory - base_sink : clamped_recent;
    const std::uint32_t room =
        effective_budget > fixed_non_sink ? effective_budget - fixed_non_sink : 0U;
    const std::uint32_t system_sink =
        actkv_sink_blocks(configured_blocks, pinned_system_tokens, available_blocks);

    std::uint32_t target_sink = base_sink;
    if (system_sink > base_sink) {
        target_sink = system_sink <= room / 2U
            ? system_sink
            : std::max(base_sink, room / 4U);
    }
    target_sink = std::min(target_sink, full_sink);
    while (target_sink > base_sink &&
           actkv_mandatory_block_count(target_sink, available_blocks, recent_blocks, media_pages) >
               effective_budget) {
        --target_sink;
    }
    return {target_sink, target_sink < full_sink};
}

enum class ActkvToolKind : std::uint8_t {
    None = 0,
    Error = 1,
    Mutation = 2,
    Read = 3,
    Other = 4,
};

struct ActkvToolMessageRegion {
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
    ActkvToolKind kind = ActkvToolKind::Other;
    std::string dedup_key;
};

struct ActkvToolStats {
    std::uint32_t tool_msgs = 0;
    std::uint32_t tool_success = 0;
    std::uint32_t tool_errors = 0;
    std::uint32_t tool_mutations = 0;
    std::uint32_t deduped_reads = 0;
};

inline std::string normalize_actkv_tool_name(std::string_view name) {
    std::string out;
    out.reserve(name.size());
    for (unsigned char ch : name) out.push_back(static_cast<char>(std::tolower(ch)));
    return out;
}

inline std::string normalize_actkv_path(std::string_view path) {
    std::string out;
    out.reserve(path.size());
    for (std::size_t i = 0; i < path.size(); ++i) {
        if (path[i] == '\\') {
            if (i + 1 < path.size() && path[i + 1] == '\\') ++i;
            out.push_back('/');
        } else {
            out.push_back(path[i]);
        }
    }
    return out;
}

inline bool contains_ci(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(haystack[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

inline std::string extract_actkv_json_target(std::string_view args_json) {
    constexpr std::string_view kKeys[] = {
        "\"path\"", "\"file_path\"", "\"target_file\"", "\"file\"", "\"name\"", "\"AbsolutePath\""
    };
    for (const auto key : kKeys) {
        const auto pos = args_json.find(key);
        if (pos == std::string_view::npos) continue;
        const auto colon = args_json.find(':', pos + key.size());
        if (colon == std::string_view::npos) continue;
        const auto q1 = args_json.find('"', colon + 1);
        if (q1 == std::string_view::npos) continue;
        auto q2 = q1 + 1;
        while (q2 < args_json.size()) {
            if (args_json[q2] == '\\') { q2 += 2; continue; }
            if (args_json[q2] == '"') break;
            ++q2;
        }
        if (q2 < args_json.size() && q2 > q1 + 1) {
            return normalize_actkv_path(args_json.substr(q1 + 1, q2 - q1 - 1));
        }
    }
    return {};
}

inline ActkvToolKind classify_actkv_tool_kind(std::string_view tool_name_lower,
                                              std::string_view result_text) {
    if (!result_text.empty() &&
        (contains_ci(result_text, "\"error\"") || contains_ci(result_text, "traceback") ||
         contains_ci(result_text, "fatal:") || contains_ci(result_text, "status\": \"error\"") ||
         contains_ci(result_text, "failed") || contains_ci(result_text, "command exited with code 1"))) {
        return ActkvToolKind::Error;
    }
    if (tool_name_lower.find("write") != std::string_view::npos ||
        tool_name_lower.find("edit") != std::string_view::npos ||
        tool_name_lower.find("patch") != std::string_view::npos ||
        tool_name_lower.find("replace") != std::string_view::npos ||
        tool_name_lower.find("create") != std::string_view::npos ||
        tool_name_lower.find("delete") != std::string_view::npos ||
        tool_name_lower.find("apply") != std::string_view::npos ||
        tool_name_lower.find("run_") != std::string_view::npos ||
        tool_name_lower == "bash" || tool_name_lower == "execute") {
        return ActkvToolKind::Mutation;
    }
    if (tool_name_lower.find("read") != std::string_view::npos ||
        tool_name_lower.find("view") != std::string_view::npos ||
        tool_name_lower.find("open") != std::string_view::npos ||
        tool_name_lower.find("get") != std::string_view::npos ||
        tool_name_lower.find("grep") != std::string_view::npos ||
        tool_name_lower.find("find") != std::string_view::npos ||
        tool_name_lower.find("search") != std::string_view::npos ||
        tool_name_lower.find("list") != std::string_view::npos) {
        return ActkvToolKind::Read;
    }
    return ActkvToolKind::Other;
}

// Select bounded mandatory pages for tool-loop history (errors, mutations, deduplicated reads,
// and latest general tool calls/results). Guarantees the returned pages never exceed
// budget_pages - protected_prefix_pages - recent_pages.
inline std::vector<std::uint32_t> actkv_select_tool_mandatory_pages(
    std::span<const ActkvToolMessageRegion> regions,
    std::uint32_t prompt_pages,
    std::uint32_t protected_prefix_pages,
    std::uint32_t budget_pages,
    std::uint32_t recent_pages,
    ActkvToolStats* out_stats = nullptr) {
    ActkvToolStats stats;
    if (regions.empty() || prompt_pages == 0 ||
        budget_pages <= protected_prefix_pages + recent_pages) {
        if (out_stats) *out_stats = stats;
        return {};
    }
    const std::uint32_t room = budget_pages - protected_prefix_pages - recent_pages;
    const std::uint32_t recent_begin = prompt_pages > recent_pages ? prompt_pages - recent_pages : 0U;
    const std::uint32_t total_cap = std::min(room, std::max(1U, budget_pages * 18U / 100U));
    const std::uint32_t error_cap = std::max(1U, budget_pages * 3U / 100U);
    const std::uint32_t mutation_cap = std::max(1U, budget_pages * 3U / 100U);
    const std::uint32_t success_cap = std::max(1U, budget_pages * 4U / 100U);
    const std::uint32_t other_cap = std::max(1U, budget_pages * 8U / 100U);

    // Keep only the newest index for each non-empty read dedup key.
    std::unordered_map<std::string_view, std::size_t> latest_read_by_key;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (regions[i].kind == ActkvToolKind::Read && !regions[i].dedup_key.empty()) {
            if (latest_read_by_key.count(regions[i].dedup_key)) ++stats.deduped_reads;
            latest_read_by_key[regions[i].dedup_key] = i;
        }
    }

    std::vector<std::uint32_t> selected;
    std::uint32_t total_used = 0;
    const auto try_add_region = [&](const ActkvToolMessageRegion& region, std::uint32_t& cat_used,
                                    std::uint32_t cat_cap) -> bool {
        if (region.begin >= region.end) return false;
        const std::uint32_t p0 = std::max(protected_prefix_pages, region.begin / 64U);
        const std::uint32_t p1 = std::min(recent_begin, (region.end + 63U) / 64U);
        if (p0 >= p1) return false;
        // Anchor up to the remaining category cap from the span end (most actionable tail/args).
        std::vector<std::uint32_t> to_add;
        for (std::uint32_t p = p0; p < p1; ++p) {
            if (std::find(selected.begin(), selected.end(), p) == selected.end()) {
                to_add.push_back(p);
            }
        }
        if (to_add.empty()) return true;
        if (cat_used + to_add.size() > cat_cap || total_used + to_add.size() > total_cap) {
            return false;
        }
        for (const auto p : to_add) {
            selected.push_back(p);
            ++cat_used;
            ++total_used;
        }
        return true;
    };

    std::uint32_t err_msgs = 0, err_pages = 0;
    std::uint32_t mut_msgs = 0, mut_pages = 0;
    std::uint32_t succ_msgs = 0, succ_pages = 0;
    std::uint32_t oth_msgs = 0, oth_pages = 0;

    for (std::size_t i = regions.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        const auto& r = regions[idx];
        if (r.kind == ActkvToolKind::Error && err_msgs < 2) {
            if (try_add_region(r, err_pages, error_cap)) { ++err_msgs; ++stats.tool_errors; ++stats.tool_msgs; }
        } else if (r.kind == ActkvToolKind::Mutation && mut_msgs < 2) {
            if (try_add_region(r, mut_pages, mutation_cap)) { ++mut_msgs; ++stats.tool_mutations; ++stats.tool_msgs; }
        } else if (r.kind == ActkvToolKind::Read) {
            if (!r.dedup_key.empty() && latest_read_by_key[r.dedup_key] != idx) continue;
            if (try_add_region(r, succ_pages, success_cap)) { ++succ_msgs; ++stats.tool_success; ++stats.tool_msgs; }
        } else if (r.kind == ActkvToolKind::Other && oth_msgs < 4) {
            if (try_add_region(r, oth_pages, other_cap)) { ++oth_msgs; ++stats.tool_msgs; }
        }
    }

    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    if (out_stats) *out_stats = stats;
    return selected;
}

} // namespace ninfer::models::qwen3_5::detail
