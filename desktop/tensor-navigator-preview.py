"""Serve the built workbench against a private, existing reference fixture; open a human preview."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from urllib.parse import urlencode
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import httpx
import uvicorn
from layerdelta.api import Credentials, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--port", type=int, default=5188)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--seed-edited", action="store_true", help="Register a private zero-channel-17 comparison checkpoint for the walkthrough")
    parser.add_argument("--stdio", action="store_true", help="Private pipe to the browser-check process; do not log this stream")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not (workspace / "reference").exists():
        if args.reference is None:
            parser.error("Supply --reference with an existing frozen fixture directory")
        shutil.copytree(args.reference.resolve(), workspace / "reference")
    creds = Credentials("tensor-navigator-preview")
    assets = Path(__file__).resolve().parent / "dist"
    app = create_app(workspace, creds, assets)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False))
    origin = f"http://127.0.0.1:{args.port}"

    def ready():
        try:
            while not server.started and not server.should_exit:
                time.sleep(.05)
            if not server.started:
                return
            # Bootstrap only our own scratch session; the launcher ticket remains unused for the browser.
            with httpx.Client(base_url=origin, cookies={"layerdelta_session": creds.cookie}, headers={"X-CSRF-Token": creds.csrf}, timeout=60) as client:
                base = "/api/v1/projects/" + creds.project
                checkpoints = client.get(base + "/checkpoints").raise_for_status().json()["items"]
                reference = next(checkpoint["checkpoint_id"] for checkpoint in checkpoints if checkpoint["origin"] == "fixture")
                graph = client.get(base + f"/checkpoints/{reference}/graph").raise_for_status().json()
                if not graph["result"]["graph"]:
                    attach = client.post(base + f"/checkpoints/{reference}/graphs", json={"provider": "builtin", "model": "reference_cnn"}).raise_for_status().json()
                    deadline = time.monotonic() + 120
                    while attach["status"] not in ("succeeded", "failed") and time.monotonic() < deadline:
                        time.sleep(.1)
                        attach = client.get(base + "/graph-attachments/" + attach["attach_id"]).raise_for_status().json()
                    if attach["status"] != "succeeded":
                        raise RuntimeError("Could not attach the reference graph")
                groups = client.get(base + f"/checkpoints/{reference}/groups").raise_for_status().json()["result"]["groups"]
                group = next(group for group in groups if any(member["tensor"] == "features.block2.conv.weight" and member["axis"] == 0 for member in group["members"]))
                if args.seed_edited:
                    from safetensors.torch import load_file, save_file
                    comparison_path = workspace / "zero-channel17-with-unbound.safetensors"
                    if not comparison_path.exists():
                        weights = load_file(str(workspace / "reference" / "model.safetensors"))
                        weights["features.block2.conv.weight"][17].zero_()
                        weights["classifier.extra"] = weights["classifier.bias"].new_tensor([0, 1, -1])
                        save_file(weights, str(comparison_path))
                    imported = client.post(base + "/checkpoint-imports", json={"path": str(comparison_path)}).raise_for_status().json()
                    deadline = time.monotonic() + 120
                    while imported["status"] not in ("succeeded", "failed") and time.monotonic() < deadline:
                        time.sleep(.1)
                        imported = client.get(base + "/checkpoint-imports/" + imported["import_id"]).raise_for_status().json()
                    if imported["status"] != "succeeded":
                        raise RuntimeError("Could not import the comparison checkpoint")
                    comparison = imported["checkpoint_id"]
                    existing = client.get(base + f"/checkpoints/{comparison}/graph").raise_for_status().json()["result"]["graph"]
                    if not existing:
                        attached = client.post(base + f"/checkpoints/{comparison}/graphs", json={"provider": "builtin", "model": "reference_cnn"}).raise_for_status().json()
                        deadline = time.monotonic() + 120
                        while attached["status"] not in ("succeeded", "failed") and time.monotonic() < deadline:
                            time.sleep(.1)
                            attached = client.get(base + "/graph-attachments/" + attached["attach_id"]).raise_for_status().json()
                        if attached["status"] != "succeeded":
                            raise RuntimeError("Could not attach the comparison graph")
            query = urlencode({"screen": "architecture", "ckpt": reference, "sel": "group:" + group["group_id"], "u": 17, "view": "3d"})
            entry = origin + "/?" + query + "#" + creds.ticket
            if args.stdio:
                print(json.dumps({"url": entry}), flush=True)
            else:
                print("Human preview listening at " + origin + "; close with Ctrl+C.", flush=True)
            if args.open:
                webbrowser.open(entry)
        except Exception as error:
            print(type(error).__name__ + ": preview bootstrap failed", file=sys.stderr, flush=True)
            server.should_exit = True

    threading.Thread(target=ready, daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
