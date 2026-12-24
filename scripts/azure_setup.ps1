# One-time setup: creates the website on Azure and lets GitHub Actions update it on every push.
# Run it in Azure Cloud Shell, or after "az login". Safe to run again. See docs/AZURE.md.
param(
    [Parameter(Mandatory = $true)][string]$App,          # Website name, must be unique: <App>.azurewebsites.net
    [string]$Group = "forgedfm",
    [string]$Location = "",                              # Empty: the nearest region your subscription allows
    [string]$Sku = "B1",
    [string]$Repo = "OlenNasser/forge-dfm"
)
$ErrorActionPreference = "Stop"

function Invoke-Az {
    $output = & az @args
    if ($LASTEXITCODE -ne 0) { throw "This Azure command failed: az $($args -join ' ')" }
    $output
}

$subscription = Invoke-Az account show --query id --output tsv
$tenant = Invoke-Az account show --query tenantId --output tsv
$repoInfo = Invoke-RestMethod "https://api.github.com/repos/$Repo"
$image = "ghcr.io/$($Repo.ToLower()):" + (Invoke-RestMethod "https://api.github.com/repos/$Repo/commits/main").sha

Write-Host "Creating the website..."
if ((Invoke-Az group exists --name $Group) -ne "true") {
    $groupLocation = if ($Location) { $Location } else { "canadacentral" }
    Invoke-Az group create --name $Group --location $groupLocation --output none
}
$plan = Invoke-Az appservice plan list --resource-group $Group --query "[?name=='$App-plan'].name" --output tsv
if (-not $plan) {
    # Student and trial subscriptions only allow a few regions, listed in a policy on the subscription.
    $regions = @("canadacentral", "canadaeast", "eastus", "eastus2", "northcentralus", "centralus", "southcentralus", "westus2", "westus3")
    if ($Location) {
        $regions = @($Location)
    } else {
        $allowed = @(Invoke-Az policy assignment list --query "[].parameters.listOfAllowedLocations.value[]" --output tsv |
            Where-Object { $_ } | ForEach-Object { $_.Replace(" ", "").ToLower() } | Select-Object -Unique)
        if ($allowed) {
            Write-Host "Regions your subscription allows: $($allowed -join ', ')"
            $regions = @($regions | Where-Object { $allowed -contains $_ }) + @($allowed | Where-Object { $regions -notcontains $_ })
        }
    }
    foreach ($region in $regions) {
        Write-Host "Trying $region..."
        & az appservice plan create --resource-group $Group --name "$App-plan" --location $region --is-linux --sku $Sku --output none
        if ($LASTEXITCODE -eq 0) { $plan = "$App-plan"; Write-Host "Created in $region."; break }
    }
    if (-not $plan) { throw "Azure refused the $Sku plan in every region tried: $($regions -join ', '). The reasons are above." }
}
$existing = Invoke-Az webapp list --resource-group $Group --query "[?name=='$App'].name" --output tsv
if (-not $existing) {
    Invoke-Az webapp create --resource-group $Group --plan "$App-plan" --name $App --container-image-name $image --output none
}
Invoke-Az webapp config appsettings set --resource-group $Group --name $App --output none --settings `
    WEBSITES_PORT=8000 WEBSITES_ENABLE_APP_SERVICE_STORAGE=true WEBSITES_CONTAINER_START_TIME_LIMIT=1200 `
    FORGEDFM_DATA_DIR=/home/forgedfm FORGEDFM_TRUST_PROXY=1 `
    FORGEDFM_AI_DAILY_CAD=2 FORGEDFM_AI_MONTHLY_CAD=10 GEMINI_MODEL=gemini-helium
Invoke-Az webapp config set --resource-group $Group --name $App --always-on true --output none
Invoke-Az webapp update --resource-group $Group --name $App --https-only true --output none

Write-Host "Letting GitHub update this website, and nothing else..."
$name = "$App-github"
$client = Invoke-Az ad app list --filter "displayName eq '$name'" --query "[0].appId" --output tsv
if (-not $client) { $client = Invoke-Az ad app create --display-name $name --query appId --output tsv }
$principal = Invoke-Az ad sp list --filter "appId eq '$client'" --query "[0].id" --output tsv
if (-not $principal) { $principal = Invoke-Az ad sp create --id $client --query id --output tsv }
$site = Invoke-Az webapp show --resource-group $Group --name $App --query id --output tsv
Invoke-Az role assignment create --role "Website Contributor" --assignee-object-id $principal `
    --assignee-principal-type ServicePrincipal --scope $site --output none

# GitHub signs in as the main branch of this repository, so no password is stored anywhere.
# Repositories created after 15 July 2026 are identified by number as well as by name.
$credentials = Invoke-Az ad app federated-credential list --id $client --query "[].name" --output tsv
if ($credentials -notcontains "github-main") {
    $owner, $repository = $repoInfo.full_name -split "/"
    if ([datetime]$repoInfo.created_at -gt [datetime]"2026-07-15") {
        $owner = "$owner@$($repoInfo.owner.id)"
        $repository = "$repository@$($repoInfo.id)"
    }
    $file = New-TemporaryFile
    @{
        name      = "github-main"
        issuer    = "https://token.actions.githubusercontent.com"
        subject   = "repo:$owner/${repository}:ref:refs/heads/main"
        audiences = @("api://AzureADTokenExchange")
    } | ConvertTo-Json | Set-Content $file -Encoding ascii
    Invoke-Az ad app federated-credential create --id $client --parameters "@$file" --output none
    Remove-Item $file
}

$site_host = Invoke-Az webapp show --resource-group $Group --name $App --query defaultHostName --output tsv
Write-Host "`nWebsite: https://$site_host"
Write-Host "`nAdd these five at https://github.com/$Repo/settings/variables/actions (New repository variable):"
$variables = [ordered]@{
    AZURE_WEBAPP_NAME     = $App
    AZURE_RESOURCE_GROUP  = $Group
    AZURE_CLIENT_ID       = $client
    AZURE_TENANT_ID       = $tenant
    AZURE_SUBSCRIPTION_ID = $subscription
}
$variables.GetEnumerator() | ForEach-Object { Write-Host ("  {0,-22} {1}" -f $_.Key, $_.Value) }
