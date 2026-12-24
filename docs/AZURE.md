# Running ForgeDFM on Azure

The website runs on Azure App Service from the included `Dockerfile`. After the one-time setup below,
**updating it is just a push to `main`**: GitHub builds the image, runs the tests inside it, and
switches the website over only if they pass. Docker is not needed on your computer.

## One-time setup

1. **Push to `main`** and wait for the "Test and deploy" run under the repository's Actions tab. It
   publishes the image and skips the Azure step until step 5 is done.
2. **Make the image public**, so Azure can download it: on your GitHub profile open Packages,
   `forge-dfm`, Package settings, Change visibility. This cannot be undone. The image holds only what
   is in this public repository.
3. **Open Azure Cloud Shell** at https://shell.azure.com and sign in. It is a terminal in the browser with
   the Azure tools ready, so nothing is installed on your computer.
4. **Create the website** from there. Pick your own unique name. The plan is `B1` (1 core, 1.75 GB), billed by
   the hour while it exists, even if the site is stopped. If the site is slow or restarts under load, move to
   `B2` (2 cores, 3.5 GB): `az appservice plan update -g forgedfm -n forgedfm-yourname-plan --sku B2`.

   ```bash
   git clone https://github.com/OlenNasser/forge-dfm.git
   cd forge-dfm
   pwsh scripts/azure_setup.ps1 -App forgedfm-yourname
   ```

5. **Add the five variables** the script prints to the repository. They are identifiers, not passwords.
6. **Add `GEMINI_API_KEY`** in the Azure portal: the web app, Settings, Environment variables. Never put
   it in the image, the repository or your command history.
7. **Deploy**: Actions, "Test and deploy", Run workflow.

## Updating

```powershell
git push
```

The website restarts on each update, which forgets parts that visitors have loaded, so avoid pushing
while someone is being shown the site. The spending record is kept. To go back to an earlier version, revert
the commit and push. Pull requests are tested but not deployed.

**Keep one instance.** Loaded parts and the spending cap live in one process, so do not scale out.

## Limiting what Gemini can cost

| Setting | Default in the image | Meaning |
| --- | --- | --- |
| `FORGEDFM_AI_DAILY_CAD` | 2 | Most the AI review may spend a day, in Canadian dollars |
| `FORGEDFM_AI_MONTHLY_CAD` | 10 | Most it may spend a month |
| `FORGEDFM_AI_REVIEWS_PER_HOUR` | 5 | Reviews one visitor may start an hour |
| `FORGEDFM_USD_TO_CAD` | 1.45 | Exchange rate, set a little high on purpose |
| `FORGEDFM_MAX_UPLOAD_MB` | 50 | Largest file accepted |

Each call reserves its worst-case cost before it is made and is refused if that could pass a limit.
Days and months are counted in UTC. Repeating a review of the same part with the same settings is free.
When a limit is reached, only the AI review pauses.

The app only knows about its own calls, so keep the limit in Google AI Studio too, as a second barrier.
Use a separate key for the website. A key from a Google project without billing uses Google's free tier
and cannot cost anything, but it has lower rate limits and Google may use its prompts to improve its
products.

## Air-gapped mode

No local model runs on the website, so choosing Air-Gapped Local there shows a short explanation and a
button back to Cloud. Nothing needs to be set. If `LOCAL_LLM_BASE_URL` points to a model server the
website can reach, the mode works by itself, but parts then leave the visitor's computer: that is a
private model, not an air-gapped one.

## Afterwards

This deletes the site and everything else in the group. The image stays on GitHub:

```powershell
az group delete --name forgedfm
```
