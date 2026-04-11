#!/usr/bin/env python3
# Harness: context isolation -- protecting the model's clarity of thought.
"""
s04_subagent.py - Subagents

Spawn a child agent with fresh messages=[]. The child works in its own
context, sharing the filesystem, then returns only a summary to the parent.

    Parent agent                     Subagent
    +------------------+             +------------------+
    | messages=[...]   |             | messages=[]      |  <-- fresh
    |                  |  dispatch   |                  |
    | tool: task       | ---------->| while tool_use:  |
    |   prompt="..."   |            |   call tools     |
    |   description="" |            |   append results |
    |                  |  summary   |                  |
    |   result = "..." | <--------- | return last text |
    +------------------+             +------------------+
              |
    Parent context stays clean.
    Subagent context is discarded.

Key insight: "Process isolation gives context isolation for free."
"""

import os
from re import sub
import subprocess
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

SYSTEM = f"You are a coding agent at {WORKDIR}. Use the task tool to delegate exploration or subtasks."
SUBAGENT_SYSTEM = f"You are a coding subagent at {WORKDIR}. Complete the given task, then summarize your findings."


# -- Tool implementations shared by parent and child --
def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"

def run_read(path: str, limit: int = None) -> str:
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    try:
        fp = safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        fp = safe_path(path)
        content = fp.read_text()
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


TOOL_HANDLERS = {
    "bash":       lambda **kw: run_bash(kw["command"]),
    "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
}

# Child gets all base tools except task (no recursive spawning)
CHILD_TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
]


# -- Subagent: fresh context, filtered tools, summary-only return --
def run_subagent(prompt: str) -> str:
    sub_messages = [{"role": "user", "content": prompt}]  # fresh context
    # 防止一直循环
    count = 0
    for _ in range(30):  # safety limit
        print('count:' + str(count))
        count += 1
        response = client.messages.create(
            model=MODEL, system=SUBAGENT_SYSTEM, messages=sub_messages,
            tools=CHILD_TOOLS, max_tokens=8000,
        )
        sub_messages.append({"role": "assistant", "content": response.content})
        
        if response.stop_reason != "tool_use":
            break
        results = []
        for block in response.content:
            if block.type == "tool_use":
                handler = TOOL_HANDLERS.get(block.name)
                output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)[:50000]})
        sub_messages.append({"role": "user", "content": results})
        # print('sub_message:' + str(sub_messages))
        '''
        sub_message:[
            {   这是主agent传给subagent的初始prompt，包括 任务描述（模型思考所得），但是将其作为 user input 给 subagent。
                'role': 'user', 
                'content': 
                    'Create a new skill module in the /Users/botongwu/Desktop/learn-cc/learn-claude-code/skills/ directory.
                    The project structure shows existing skills like: agent-builder, code-review, mcp-builder, pdf
                    Create a new skill called "calculator" that includes:
                        1. A SKILL.md file with basic documentation about what the skill does (math operations like add, subtract, multiply, divide)
                        2. A simple scripts/ folder with a basic reference script
                    Follow the pattern of the existing skills - look at skills/agent-builder/SKILL.md for reference on the format.
                    The task is complete when you have created:
                        - skills/calculator/SKILL.md
                        - skills/calculator/scripts/ folder with at least one script file
                    Just create these files - do NOT run them.'
            }, 
            {   这是 subagent 第一次调用模型思考后的结果，第一次调用的结果：模型决定使用 Tool:bash 查看当前文件目录
                'role': 'assistant', 
                'content': [
                    ThinkingBlock(signature='55271d1ce559100df1e2566a5c1eb5743aa98378620c37aca8e9002f61b5a27f', 
                    thinking='The user wants me to create a new skill module called "calculator" in the /Users/botongwu/Desktop/learn-cc/learn-claude-code/skills/ directory. 
                    I need to:
                        1. First, look at the existing skills structure to understand the pattern
                        2. Look at skills/agent-builder/SKILL.md for reference
                        3. Create a new skill called "calculator" with:
                            - A SKILL.md file with documentation about math operations
                            - A scripts/ folder with at least one script file
                    Let me start by examining the existing skill structure.', type='thinking'), 
                    ToolUseBlock(id='call_function_i2ebtutkfb9f_1', caller=None, input={'command': 'ls -la /Users/botongwu/Desktop/learn-cc/learn-claude-code/skills/'}, name='bash', type='tool_use')]
            }, 
                
            {   将 subagent 第一次思考作为新的 用户prompt，新一轮循环时输入给模型
                'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'call_function_i2ebtutkfb9f_1', 'content': 'total 0
                drwxr-xr-x   6 botongwu  staff  192  4月  3 10:41 .
                drwxr-xr-x  23 botongwu  staff  736  4月 11 13:25 ..
                drwxr-xr-x   5 botongwu  staff  160  4月  3 10:41 agent-builder
                drwxr-xr-x   3 botongwu  staff   96  4月  3 10:41 code-review
                drwxr-xr-x   3 botongwu  staff   96  4月  3 10:41 mcp-builder
                drwxr-xr-x   3 botongwu  staff   96  4月  3 10:41 pdf'}]
            }
        ]
        '''
    # Only the final text returns to the parent -- child context is discarded

    # 经过多轮工具调用后，subagent对任务完成情况自动进行总结并输出：
    # I've created the new agent module `s13_new_module.py` 
    # at `/Users/botongwu/Desktop/learn-cc/learn-claude-code/agents/s13_new_module.py`.
    return "".join(b.text for b in response.content if hasattr(b, "text")) or "(no summary)"


# -- Parent tools: base tools + task dispatcher --
PARENT_TOOLS = CHILD_TOOLS + [
    {"name": "task", "description": "Spawn a subagent with fresh context. It shares the filesystem but not conversation history.",
     "input_schema": {"type": "object", "properties": {"prompt": {"type": "string"}, "description": {"type": "string", "description": "Short description of the task"}}, "required": ["prompt"]}},
]

def agent_loop(messages: list):
    while True:
        # 将格式化后的用户输入传给模型，返回思考后的response。
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=PARENT_TOOLS, max_tokens=8000,
        )
        # 将模型思考后的response添加到messages中，作为assistant的回复。
        messages.append({"role": "assistant", "content": response.content})
        # 如果模型没有调用工具，则返回。
        if response.stop_reason != "tool_use":
            return
        results = []
        # 处理模型调用的工具。
        for block in response.content:
            if block.type == "tool_use":
                # 如果模型调用了task工具，则调用run_subagent。
                if block.name == "task":
                    # print('block.input:' + str(block.input))
                    '''
                    block.input:
                    {'description': 'Create a new agent module', 
                    'prompt': "Create a new agent module called `s05_skill_loading.py` in the `/Users/botongwu/Desktop/learn-cc/learn-claude-code/agents/` directory. 
                    Actually, looking at the directory, s05_skill_loading.py already exists. Let me create a new one instead - let's create `s13_new_module.py` that demonstrates basic agent functionality with a simple skill loading pattern.
                    \n\nThe new module should:
                    \n1. Have a clear docstring explaining what it does
                    \n2. Include basic agent loop pattern 
                    \n3. Demonstrate loading a skill from the skills/ directory
                    \n4. Have some example interactions
                    \n\nWrite the complete Python file to `/Users/botongwu/Desktop/learn-cc/learn-claude-code/agents/s13_new_module.py`"}
                    '''
                    # 工具 task 的 input_schema 里只有 prompt 是 required，description 是可选的：
                    desc = block.input.get("description", "subtask")
                    prompt = block.input.get("prompt", "")
                    print(f"> task ({desc}): {prompt[:80]}")
                    output = run_subagent(prompt)
                else:
                    handler = TOOL_HANDLERS.get(block.name)
                    output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                print(f"  {str(output)[:200]}")
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    history = []
    while True:
        try:
            query = input("\033[36ms04 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        print()
