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
    std::cout << "ActKV policy/CLI checks: " << (failures ? "FAIL" : "PASS") << '\n';
    return failures ? 1 : 0;
}
