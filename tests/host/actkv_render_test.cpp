#include "models/qwen3_5/frontend/chat_template.h"
#include <iostream>
#include <string>
#include <vector>

using ninfer::ChatRole;
using namespace ninfer::models::qwen3_5::frontend;

int main() {
    const auto compiled = CompiledChatTemplate::resolve(R"JINJA({% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}{% if message.tool_calls is defined %}{% for call in message.tool_calls %}<tool_call>{{ call.function.name }} {{ call.function.arguments | tojson }}</tool_call>{% endfor %}{% endif %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %})JINJA");
    int failures = 0;
    const auto check = [&](bool ok, const char* name) {
        if (!ok) { ++failures; std::cerr << "FAIL " << name << '\n'; }
    };
    const auto message = [](ChatRole role, const char* text) {
        ChatMessage m; m.role = role; m.parts.push_back(ChatPart::text_part(text)); return m;
    };
    const auto query_text = [](const RenderedChat& r) {
        return r.memory_query ? r.text.substr(r.memory_query->begin,
            r.memory_query->end-r.memory_query->begin) : std::string{};
    };
    std::vector<ChatMessage> messages{
        message(ChatRole::System,"KEEP_SYSTEM"), message(ChatRole::User,"CURRENT_TASK"),
        message(ChatRole::Assistant,"ACTION_READ_FILE"), message(ChatRole::Tool,"OBSERVATION_DATA")};
    check(!compiled.render(messages).memory_query, "default tool continuation unchanged");
    ChatRenderOptions options; options.actkv = true;
    const auto action = compiled.render(messages,options);
    check(query_text(action) == "ACTION_READ_FILE", "action comes from rendered assistant provenance");
    check(action.text == compiled.render(messages).text, "ActKV preserves rendered model input bytes");
    check(action.message_boundaries[2].has_value(), "instruction/task frontier is proven");
    messages.push_back(message(ChatRole::User,"NEW_TASK"));
    check(query_text(compiled.render(messages,options)) == "NEW_TASK", "new task replaces historical action");
    messages.resize(4);
    messages[2].parts.clear();
    messages[2].tool_calls.push_back({"call_1","read_file",R"({"path":"UNIQUE_TARGET.cpp"})"});
    const auto tool_call = query_text(compiled.render(messages,options));
    check(tool_call.find("read_file") != std::string::npos &&
        tool_call.find("UNIQUE_TARGET.cpp") != std::string::npos,
        "tool-call-only action includes rendered function and arguments");
    check(tool_call.find("OBSERVATION_DATA") == std::string::npos,
        "tool observation is outside action Query");
    messages[2] = message(ChatRole::Assistant,"ACTION_SECOND_FILE");
    check(query_text(compiled.render(messages,options)) == "ACTION_SECOND_FILE",
        "action query changes across agent rounds");
    messages[3] = message(ChatRole::User,"<tool_response>compat observation</tool_response>");
    check(query_text(compiled.render(messages,options)) == "ACTION_SECOND_FILE",
        "compatibility tool response cannot replace action Query");
    messages[2] = message(ChatRole::Assistant,"");
    messages[2].reasoning_content = "HIDDEN_REASONING_MUST_NOT_BECOME_QUERY";
    check(query_text(compiled.render(messages,options)) == "CURRENT_TASK",
        "unrendered reasoning cannot become an action Query");
    messages[1] = message(ChatRole::User,"REPEATED");
    messages[2] = message(ChatRole::Assistant,"REPEATED");
    messages[3] = message(ChatRole::Tool,"REPEATED");
    const auto repeated = compiled.render(messages,options);
    const std::string marker = "<|im_start|>assistant\n";
    check(repeated.memory_query && repeated.memory_query->begin == repeated.text.find(marker)+marker.size(),
        "identical tool and user strings cannot redirect assistant provenance");
    messages[1] = message(ChatRole::User,"CURRENT_TASK");
    messages.resize(2);
    check(query_text(compiled.render(messages,options)) == "CURRENT_TASK", "first human fallback");
    check(query_text(compiled.render(messages)) == "CURRENT_TASK", "default ordinary query unchanged");
    std::cout << "ActKV native Jinja render checks: " << (failures ? "FAIL" : "PASS") << '\n';
    return failures ? 1 : 0;
}
