#!/usr/bin/env bash
# Gør en ny Ubuntu- eller Debian-server klar til botten med rigtige penge. Tænder ikke for noget. Kan køres igen, når botten skal opdateres.
#   curl -fsSL https://raw.githubusercontent.com/sofussoltoft-netizen/nordictrades/main/server/installer.sh | sudo bash
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Kør med sudo."; exit 1; }
if systemctl is-active -q glemtebud; then echo "Botten kører. Skriv først: bot sluk"; exit 1; fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -yq git python3-venv unattended-upgrades
id bot >/dev/null 2>&1 || useradd --create-home --shell /usr/sbin/nologin bot
if [ -d /opt/nordictrades/.git ]; then
  git -C /opt/nordictrades pull -q --ff-only
else
  git clone -q --depth 1 -b "${GREN:-main}" https://github.com/sofussoltoft-netizen/nordictrades /opt/nordictrades
fi
[ -d /opt/bot-python ] || python3 -m venv /opt/bot-python
/opt/bot-python/bin/pip install -q -r /opt/nordictrades/requirements.txt

cat > /etc/systemd/system/glemtebud.service <<'U'
[Unit]
Description=Glemte bud med rigtige penge
After=network-online.target
Wants=network-online.target

[Service]
User=bot
WorkingDirectory=/opt/nordictrades
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart=/opt/bot-python/bin/python -u -m bots.rigtig start
Restart=on-failure
RestartPreventExitStatus=2
RestartSec=30
# Når botten bliver slukket, får den tid til at sælge alt
TimeoutStopSec=420
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=/home/bot

[Install]
WantedBy=multi-user.target
U

cat > /usr/local/bin/bot <<'U'
#!/usr/bin/env bash
# Styrer botten: bot opsaet | tjek | proev | taend | sluk | status | log | nulstil
[ "$(id -u)" = 0 ] || exec sudo "$0" "$@"
koer() { cd /opt/nordictrades && exec sudo -u bot -H PYTHONDONTWRITEBYTECODE=1 /opt/bot-python/bin/python -u -m bots.rigtig "$@"; }
case "${1:-}" in
  opsaet|tjek|proev|status|nulstil) koer "$@" ;;
  taend) systemctl enable --now glemtebud && echo "Botten er tændt. De første 15 minutter måler den kun. Skriv 'bot log' for at følge med." ;;
  sluk) echo "Sælger alt og slukker. Det kan tage et par minutter."; systemctl disable --now glemtebud; koer status ;;
  log) exec journalctl -u glemtebud -n 50 -f -o cat ;;
  *) echo "Skriv: bot opsaet, bot tjek, bot proev, bot taend, bot sluk, bot status, bot log eller bot nulstil"; exit 1 ;;
esac
U
chmod 755 /usr/local/bin/bot
systemctl daemon-reload
echo "Klar. Skriv nu: bot opsaet"
