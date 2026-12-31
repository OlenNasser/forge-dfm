# ForgeDFM demo

A server-free demo of [ForgeDFM](https://github.com/OlenNasser/forge-dfm), a manufacturability checker for CAD parts.

It is the app's real interface with results saved from the real app for the five sample parts, at default settings. The AI reviews were made by our trained offline model and are replayed; nothing runs live. To check your own parts or change settings, [download the app](https://github.com/OlenNasser/forge-dfm#run-it-on-your-computer).

## Put it on GitHub Pages

Settings > Pages > Deploy from a branch > `demo` / `(root)`.

## Rebuild

From this folder, with a ForgeDFM checkout that has its `.venv`, Node/npm, and Ollama serving `forge-dfm-local`:

```
/path/to/forge-dfm/.venv/bin/python build_demo.py /path/to/forge-dfm
```

To preview, run `python3 -m http.server` here and open the address it prints.
