from agent.tools import TOOL_REGISTRY, TOOLS, calculator, execute_tool, read_file


assert calculator("(1234*56)/7") == {"ok": True, "result": 9872.0}
assert calculator("2**1000")["ok"] is False
assert calculator("__import__('os')")["ok"] is False
assert read_file("../.env")["ok"] is False
assert read_file("missing.txt")["ok"] is False
assert read_file("notes.txt")["ok"] is True
assert execute_tool("nope", "{}")["ok"] is False
assert execute_tool("calculator", "not json")["ok"] is False
assert {item["function"]["name"] for item in TOOLS} == set(TOOL_REGISTRY)
listed_files = execute_tool("list_files", "")
assert listed_files["ok"] is True
assert {"notes.txt", "ideas.txt"} <= set(listed_files["files"])
assert execute_tool("list_tasks", "")["ok"] is True
assert execute_tool("list_tasks", None)["ok"] is True

print("All tool tests passed.")
