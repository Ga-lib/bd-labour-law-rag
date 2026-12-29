"""Drive the MCP server with the SDK's real client, on the real Act.

python scripts/mcp_smoke.py                             # stdio: launches the server itself
python scripts/mcp_smoke.py --url http://host/mcp       # a running HTTP server
python scripts/mcp_smoke.py --dump 101 92               # print sections in full
"""

from __future__ import annotations

import argparse
import os
import sys

import anyio
from mcp import Client, StdioServerParameters


async def run(args: argparse.Namespace) -> None:
    server = args.url or StdioServerParameters(
        command=sys.executable, args=["-m", "rag.mcp_server"], env=dict(os.environ)
    )
    async with Client(server, read_timeout_seconds=300) as client:
        for number in args.dump:
            r = await client.call_tool("get_section", {"number": number})
            assert not r.is_error, r.content
            s = r.structured_content
            print(f"\n===== §{s['section']} {s['title']} (p. {s['pages']}) =====\n{s['text']}")
        if args.dump:
            return

        names = sorted(t.name for t in (await client.list_tools()).tools)
        assert names == ["get_section", "search_labour_law"], names
        print("tools:", ", ".join(names))

        for _ in range(args.repeat):
            r = await client.call_tool(
                "search_labour_law", {"query": "What rate must be paid for overtime work?"}
            )
            assert not r.is_error, r.content
            hits = r.structured_content["results"]
            assert "108" in [h["section"] for h in hits], [h["section"] for h in hits]
        print('search_labour_law("What rate must be paid for overtime work?"):')
        for h in hits:
            print(f"  {h['citation']:<14} p.{h['pages']:<7} {h['title']}")
        print(f"\ntop passage:\n{hits[0]['text'][:600]}")

        r = await client.call_tool("get_section", {"number": "27"})
        assert not r.is_error, r.content
        s = r.structured_content
        assert s["section"] == "27" and "60" in s["text"]
        print(f'\nget_section("27"): §{s["section"]} {s["title"]} (p. {s["pages"]})')
        print(s["text"][:600])

        for number in ("Schedule 1", "2"):
            r = await client.call_tool("get_section", {"number": number})
            assert not r.is_error, r.content
            print(f'get_section("{number}"): {len(r.structured_content["text"])} characters')

        r = await client.call_tool("get_section", {"number": "999"})
        assert r.is_error
        print(f'get_section("999") -> error: {r.content[0].text}')
        r = await client.call_tool("search_labour_law", {"query": "x" * 501})
        assert r.is_error
        print("501-character query -> rejected")
    print("OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dump", nargs="*", default=[])
    anyio.run(run, ap.parse_args())


if __name__ == "__main__":
    main()
