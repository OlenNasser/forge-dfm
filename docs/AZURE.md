# Running ForgeDFM on Azure

These steps use Azure App Service with the included `Dockerfile`. Azure builds the image, so Docker is
not needed on your computer. Run them in PowerShell from the repository folder, after `az login`.

Pick your own unique values for the two names. `B2` has 3.5 GB of memory, which the CAD library needs.
It is billed by the hour while it exists, so check the current price first and delete it afterwards.

```powershell
$app = "forgedfm-yourname"
$registry = "forgedfmyourname"
$group = "forgedfm"

az group create --name $group --location canadacentral
az acr create --resource-group $group --name $registry --sku Basic --admin-enabled true
az acr build --registry $registry --image forgedfm:latest .
az appservice plan create --resource-group $group --name "$app-plan" --is-linux --sku B2
az webapp create --resource-group $group --plan "$app-plan" --name $app --container-image-name "$registry.azurecr.io/forgedfm:latest"
```

If the site cannot pull the image, open the web app in the Azure portal, then Deployment Center, and
choose this registry there.

Settings (the storage and data folder keep the spending record across restarts):

```powershell
az webapp config appsettings set --resource-group $group --name $app --settings WEBSITES_PORT=8000 WEBSITES_ENABLE_APP_SERVICE_STORAGE=true FORGEDFM_DATA_DIR=/home/forgedfm FORGEDFM_TRUST_PROXY=1 FORGEDFM_AI_DAILY_CAD=2 FORGEDFM_AI_MONTHLY_CAD=10 GEMINI_MODEL=gemini-helium
az webapp config set --resource-group $group --name $app --always-on true
az webapp update --resource-group $group --name $app --https-only true
```

Add `GEMINI_API_KEY` yourself in the portal under Environment variables, so it does not end up in your
command history. Never put it in the image or the repository.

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

This deletes the site, the image and everything else in the group:

```powershell
az group delete --name $group
```
