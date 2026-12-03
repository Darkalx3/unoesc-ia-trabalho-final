#!/usr/bin/env bash
# Publica (ou atualiza) o agente na VM do Google Compute Engine, com HTTPS no domínio próprio.
# Rodar NA VM:   bash instalar_vm.sh           -> publica a branch main
#                bash instalar_vm.sh <hash>    -> publica um commit específico (o entregue no links.txt)
# Antes, crie na VM o arquivo ~/ia.env com a linha GEMINI_API_KEY=... (a chave fica SÓ na VM, nunca no GitHub).
set -euo pipefail
REPO="https://github.com/Darkalx3/unoesc-ia-trabalho-final.git"
DIR="$HOME/unoesc-ia-trabalho-final"
DOMINIO="${DOMINIO:-ia.krzjzaniack.com.br}"
COMMIT="${1:-origin/main}"

[ -f "$HOME/ia.env" ] || { echo "Crie $HOME/ia.env com a linha GEMINI_API_KEY=... e rode de novo."; exit 1; }
if ! command -v docker >/dev/null || ! command -v git >/dev/null; then
  sudo apt-get update -qq && sudo apt-get install -y -qq docker.io git
fi
if [ -d "$DIR/.git" ]; then git -C "$DIR" fetch -q origin; else git clone -q "$REPO" "$DIR"; fi
git -C "$DIR" checkout -q --detach "$COMMIT"
echo "Commit publicado: $(git -C "$DIR" rev-parse --short HEAD)"

sudo docker build -q -t ia-bank-marketing "$DIR"
sudo docker network inspect ia >/dev/null 2>&1 || sudo docker network create ia >/dev/null
sudo docker rm -f ia-app ia-caddy >/dev/null 2>&1 || true
sudo docker run -d --name ia-app --restart unless-stopped --network ia --env-file "$HOME/ia.env" \
  --log-opt max-size=10m ia-bank-marketing >/dev/null
sudo docker run -d --name ia-caddy --restart unless-stopped --network ia -p 80:80 -p 443:443 \
  -e DOMINIO="$DOMINIO" -v "$DIR/deploy/Caddyfile:/etc/caddy/Caddyfile:ro" -v caddy_data:/data caddy:2 >/dev/null
sleep 8
sudo docker exec ia-app python -c "import urllib.request;print(urllib.request.urlopen('http://localhost:8080/saude').read().decode())"
echo "Pronto: https://$DOMINIO/saude   |   log das etapas: sudo docker logs -f ia-app"
