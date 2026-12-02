"""Agent communication methods compared in the experiments.

prompt  memory is pushed into each agent's prompt as English lines (the default, used by the UI)
mcp     agents pull memory themselves through MCP tool calls (comm/mcp_server.py, comm/mcp_bridge.py)
token   memory is pushed as compact fixed-vocabulary codes plus a legend (comm/token_protocol.py)
"""
COMM_MODES = ("prompt", "mcp", "token")
