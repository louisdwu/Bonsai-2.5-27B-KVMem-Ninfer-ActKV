#include "models/qwen3_5/frontend/actkv_policy.h"
#include "product/kvmem_cli_options.h"
#include <array>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer::models::qwen3_5::detail;

int main() {
    int failures = 0;
    const auto check = [&](bool condition, const char* name) {
        if (!condition) { std::cerr << "FAIL " << name << '\n'; ++failures; }
    };
    using R = ActkvQueryRegion;
    const std::array loop{R{true,false,10,20}, R{false,true,30,40}, R{false,false,50,80}};
    check(actkv_query_index(loop,80) == 1, "action wins over tool observation");
    const std::array next_task{loop[0],loop[1],R{true,false,81,95}};
    check(actkv_query_index(next_task,95) == 2, "new human task supersedes stale action");
    const std::array hidden_action{loop[0],loop[1],R{false,true,0,0},loop[2]};
    check(actkv_query_index(hidden_action,80) == 0, "hidden latest action falls back to human");
    const std::array truncated{loop[0],R{false,true,30,100},loop[2]};
    check(actkv_query_index(truncated,80) == 0, "truncated action cannot become Query");
    const std::array hidden_human{loop[0],loop[1],R{true,false,0,0}};
    check(!actkv_query_index(hidden_human,80), "hidden new task cannot reuse old Query");
    const std::array observations{R{false,false,0,40}};
    check(!actkv_query_index(observations,40), "tool-only history has no Query");
    check(!actkv_query_index({},80), "empty history");
    check(actkv_query_index(std::array{R{false,true,10,20}},20) == 0, "imported action history");
    check(actkv_sink_blocks(1,0,100) == 1, "configured sink preserved");
    check(actkv_sink_blocks(1,65,100) == 2, "prefix rounds up to whole pages");
    check(actkv_sink_blocks(4,65,100) == 4, "explicit larger sink preserved");
    check(actkv_sink_blocks(1,6400,100) == 100, "no quarter-budget truncation");
    check(actkv_sink_blocks(1,6400,3) == 3, "partial prefill protects evaluated prefix");
    check(actkv_sink_blocks(1,65,0) == 0, "empty native history");
    check(actkv_sink_blocks(1,std::numeric_limits<std::uint32_t>::max(),100000000) == 67108864,
        "rounding cannot overflow uint32");
    // Image + pinned prefix budget check (mirrors memory_image_pages):
    // 2 image pages (at pages 10, 11) + 3 pinned prefix pages (192 tokens) + 1 recent = 6 pages.
    check(actkv_sink_blocks(1, 192, 16) == 3, "pinned prefix expands image check sink");
    validate_actkv_mandatory(6, 6);
    bool image_rejected = false;
    try { validate_actkv_mandatory(6, 5); } catch (const std::invalid_argument&) { image_rejected = true; }
    check(image_rejected, "image + pinned prefix overflow caught against budget");
    validate_actkv_mandatory(4,4);
    bool rejected = false;
    try { validate_actkv_mandatory(5,4); } catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find("no silent truncation") != std::string::npos;
    }
    check(rejected, "mandatory overflow reports protected-task limit");
    ninfer::product::NativeRetentionOptions retention;
    kvmem::CliOptions memory;
    const auto no_value = [](const char*) -> const char* { throw std::logic_error("flag consumed a value"); };
    check(!retention.actkv && !ninfer::KvmemOptions{}.actkv, "baseline remains opt-out");
    check(retention.parse("--kvmem-actkv",no_value,memory) && retention.actkv && memory.auxiliary_set,
        "native CLI forwards experimental flag without layerwise limits");
    check(!memory.layerwise_limits_set, "ActKV does not enable layerwise mode");
    check(!retention.parse("--unknown",no_value,memory), "unknown CLI option stays unhandled");

    // Tool-message classification & deduplicated read anchor tests:
    check(normalize_actkv_tool_name("Read_File") == "read_file", "lowercase tool name");
    check(extract_actkv_json_target("{\"path\":\"src\\\\main.cpp\"}") == "src/main.cpp",
        "extract & normalize json path");
    check(classify_actkv_tool_kind("edit_file", "{\"status\": \"error\", \"msg\": \"mismatch\"}") == ActkvToolKind::Error,
        "error output overrides mutation tool classification");
    check(classify_actkv_tool_kind("edit_file", "ok updated 3 lines") == ActkvToolKind::Mutation,
        "successful mutation classified as Mutation");
    check(classify_actkv_tool_kind("read_file", "contents...") == ActkvToolKind::Read,
        "read tool classified as Read");
    const std::vector<ActkvToolMessageRegion> tool_regions{
        {2 * 64, 3 * 64, ActkvToolKind::Read, "read_file:a.py"},     // page 2 (stale read)
        {4 * 64, 5 * 64, ActkvToolKind::Error, "edit_file:a.py"},    // page 4 (error)
        {6 * 64, 7 * 64, ActkvToolKind::Read, "read_file:a.py"},     // page 6 (latest read of a.py)
        {8 * 64, 9 * 64, ActkvToolKind::Mutation, "edit_file:a.py"}, // page 8 (mutation)
    };
    ActkvToolStats stats{};
    const auto tool_pages = actkv_select_tool_mandatory_pages(
        tool_regions, /*prompt_pages=*/12, /*prefix=*/2, /*budget=*/100, /*recent=*/1, &stats);
    check(stats.deduped_reads == 1 && stats.tool_errors == 1 && stats.tool_mutations == 1 &&
          stats.tool_success == 1, "tool stats reflect error+mutation+deduped read");
    check(std::find(tool_pages.begin(), tool_pages.end(), 2U) == tool_pages.end() &&
          std::find(tool_pages.begin(), tool_pages.end(), 4U) != tool_pages.end() &&
          std::find(tool_pages.begin(), tool_pages.end(), 6U) != tool_pages.end() &&
          std::find(tool_pages.begin(), tool_pages.end(), 8U) != tool_pages.end(),
        "stale duplicate read dropped while keeping latest read, error, and mutation");
    const auto tight_pages = actkv_select_tool_mandatory_pages(
        tool_regions, /*prompt_pages=*/12, /*prefix=*/9, /*budget=*/10, /*recent=*/1, nullptr);
    check(tight_pages.empty(), "zero available room never overflows budget");

    // Fallback sink resolution for oversized first-user / compact prompts:
    const auto fit_res = actkv_resolve_sink_blocks(
        /*configured=*/1, /*pinned_prefix=*/4917, /*pinned_system=*/2917,
        /*available=*/300, /*budget=*/256, /*recent=*/16);
    check(!fit_res.task_fallback && fit_res.sink_blocks == 77,
        "task within budget keeps full pinned_prefix without fallback");

    // Compact prompt: 78 system tokens + 19,154 user tokens (> 256 budget pages)
    const auto compact_res = actkv_resolve_sink_blocks(
        /*configured=*/1, /*pinned_prefix=*/19232, /*pinned_system=*/78,
        /*available=*/301, /*budget=*/256, /*recent=*/16);
    check(compact_res.task_fallback && compact_res.sink_blocks == 2,
        "oversized compact prompt falls back to system sink leaving dynamic KVMem room");

    // Huge single-turn user prompt with normal 2,917-token system prompt:
    const auto single_turn_res = actkv_resolve_sink_blocks(
        /*configured=*/1, /*pinned_prefix=*/40000, /*pinned_system=*/2917,
        /*available=*/625, /*budget=*/256, /*recent=*/16);
    check(single_turn_res.task_fallback && single_turn_res.sink_blocks == 46,
        "oversized user prompt preserves full system prefix when <= half dynamic room");

    // Huge system prompt exceeding half of dynamic room (240 / 2 = 120 pages):
    const auto huge_sys_res = actkv_resolve_sink_blocks(
        /*configured=*/1, /*pinned_prefix=*/20000, /*pinned_system=*/12000,
        /*available=*/320, /*budget=*/256, /*recent=*/16);
    check(huge_sys_res.task_fallback && huge_sys_res.sink_blocks == 60,
        "huge system prompt caps fallback at quarter of non-recent room");

    // Image pages already exceeding budget cannot be rescued by task fallback:
    const std::array<std::uint32_t, 5> heavy_media{2, 3, 4, 5, 6};
    const auto media_overflow = actkv_resolve_sink_blocks(
        /*configured=*/1, /*pinned_prefix=*/640, /*pinned_system=*/64,
        /*available=*/12, /*budget=*/6, /*recent=*/2, heavy_media);
    check(!media_overflow.task_fallback && media_overflow.sink_blocks == 1 &&
          actkv_mandatory_block_count(media_overflow.sink_blocks, 12, 2, heavy_media) > 6,
        "media overflow remains detectable for rejection");
    std::cout << "ActKV policy/CLI checks: " << (failures ? "FAIL" : "PASS") << '\n';
    return failures ? 1 : 0;
}
