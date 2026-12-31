// The demo has no server: answer the app's /api/ calls from the results saved in data/.
(() => {
  const APP_URL = "https://github.com/OlenNasser/forge-dfm#run-it-on-your-computer";
  const REPLAY_STEP_MS = 700;
  const realFetch = window.fetch.bind(window);
  const files = new Map();

  function load(path) {
    if (!files.has(path)) {
      const request = realFetch(`data/${path}`).then((res) => {
        if (!res.ok) throw new Error(`Could not load the saved data (HTTP ${res.status}).`);
        return res.json();
      });
      request.catch(() => files.delete(path));
      files.set(path, request);
    }
    return files.get(path);
  }

  let dialog;
  function showDialog(title, message) {
    if (!dialog) {
      dialog = document.createElement("dialog");
      dialog.id = "demoDialog";
      dialog.setAttribute("aria-labelledby", "demoDialogTitle");
      dialog.className =
        "m-auto w-[min(92vw,26rem)] rounded-xl bg-surface-900 border border-slate-700 p-5 text-slate-300 shadow-2xl backdrop:bg-black/70";
      dialog.innerHTML = `
        <h2 id="demoDialogTitle" class="text-sm font-semibold text-heading"></h2>
        <p class="mt-2 text-xs leading-relaxed"></p>
        <form method="dialog" class="mt-4 flex flex-wrap justify-end gap-2 text-xs font-semibold">
          <button class="px-3 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100">Close</button>
          <a href="${APP_URL}" target="_blank" rel="noopener" autofocus class="px-3 py-1.5 rounded-md bg-sky-600 hover:bg-sky-500 text-white">Download the app</a>
        </form>`;
      document.body.appendChild(dialog);
    }
    dialog.querySelector("h2").textContent = title;
    dialog.querySelector("p").textContent = message;
    if (!dialog.open) dialog.showModal();
  }

  function needsFullApp(message) {
    showDialog("That needs the full app", message);
    return json({ detail: message }, 400);
  }

  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

  const sameSettings = (a = {}, b = {}) => {
    const keys = Object.keys(b);
    return Object.keys(a).length === keys.length && keys.every((k) => a[k] === b[k]);
  };

  const isPatched = (id) => id.startsWith("patched_");
  const part = (id) => load(`parts/${encodeURIComponent(id)}.json`);
  const mesh = (name) => load(`mesh/${name}.json`);

  async function checkSettings(body) {
    const defaults = await load("defaults.json");
    return sameSettings(body.overrides, defaults[body.process_id]);
  }

  const SETTINGS_MESSAGE =
    "This online demo only has saved results for the default settings. Pick the process again to reset its sliders and set the build axis to AUTO, or download the app to use your own settings.";

  function replay(saved) {
    const events = [...saved.events, { type: "result", review: saved.review }];
    const encoder = new TextEncoder();
    let i = 0;
    return new Response(
      new ReadableStream({
        async pull(controller) {
          await new Promise((done) => setTimeout(done, REPLAY_STEP_MS));
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(events[i++])}\n\n`));
          if (i === events.length) controller.close();
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } }
    );
  }

  async function answer(path, options) {
    if (path === "local-model") return json({ available: true });
    if (path === "profiles" || path === "samples") return json(await load(`${path}.json`));
    // Only the file's name matters: upload recognises the sample by it
    if (path.startsWith("samples/")) return new Response("sample");

    if (path === "upload") {
      const id = options.body.get("file").name.replace(/\.step$/i, "");
      const { samples } = await load("samples.json");
      if (!samples.some((s) => s.filename === `${id}.step`)) {
        return needsFullApp("This demo only has the sample parts. Download the app to check your own.");
      }
      const { upload } = await part(id);
      return json({ ...upload, mesh_id: id, mesh: await mesh(upload.mesh) });
    }

    const body = JSON.parse(options.body);
    const id = body.mesh_id;
    if (path === "analyze") {
      if (!(await checkSettings(body))) return needsFullApp(SETTINGS_MESSAGE);
      const saved = (await part(id)).analyze[body.process_id];
      return json({ report: saved.report, mesh: await mesh(saved.mesh) });
    }
    if (path === "shootout") return json((await part(id)).shootout);
    if (path === "ai-review/stream") {
      if (isPatched(id)) {
        return needsFullApp(
          "This online demo has no saved AI review of the patched part. Switch back to the original, or download the app to review patched parts."
        );
      }
      if (!(await checkSettings(body))) return needsFullApp(SETTINGS_MESSAGE);
      const saved = (await part(id)).reviews[body.process_id];
      if (!saved) return needsFullApp("This review was not saved in the demo. The full app can run it.");
      return replay(saved);
    }
    return json({ detail: "Not available in the demo." }, 404);
  }

  window.fetch = (input, options) =>
    typeof input === "string" && input.startsWith("/api/")
      ? answer(input.slice("/api/".length), options)
      : realFetch(input, options);

  window.demo = {
    onlySamples() {
      showDialog(
        "This demo only has the sample parts",
        "Choose one from Load Sample Part, or download the app to check your own part."
      );
    },
    download(id) {
      const link = document.createElement("a");
      link.href = `data/patched/${encodeURIComponent(id)}.step`;
      link.download = `${id.replace(/-[0-9a-f]{8}$/, "")}.step`;
      document.body.appendChild(link);
      link.click();
      link.remove();
    },
  };
})();
