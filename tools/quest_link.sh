#!/bin/bash
# Keeps the Quest app connected to the GPU servers: an ssh tunnel carries this computer's ports to the GPU machine,
# and the headset reaches this computer by cable or over Wi-Fi. Every few seconds it checks each link and rebuilds
# the ones that dropped (ssh tunnels go when the network blips; the headset's Wi-Fi adb goes when it sleeps), and
# prints a line whenever the state changes.
#
#   tools/quest_link.sh [--wifi | --direct <package>] <gpu host> [headset:local ...]
#
# <gpu host>: the ssh host running the servers. Each headset:local pair sends the app's 127.0.0.1:<headset> to this
# computer's <local> port, which the tunnel forwards to the same port on the GPU machine. Default: 8000:8000
# 8001:8001 (segmentation and tracking, live ask). Example: tools/quest_link.sh gpu-box 8000:8002 8001:8001
#
# Modes:
# - cable (the default): adb reverse over USB. The steadiest.
# - --wifi: adb reverse over Wi-Fi. Works with any build, but adb carries every request over one connection, so a
#   large upload holds up the rest and tracking stalls now and then.
# - --direct <package> (the installed app's id, e.g. com.spatiallive.app): straight over Wi-Fi. The tunnel also
#   listens on the local network, which makes the servers reachable from it, and the script tells the app this
#   computer's address (ServerAddress.cs reads the file it writes into the app's folder); adb over Wi-Fi only
#   carries that, and the adb reverse forwards stay as the fallback. If the headset cannot reach this computer (a
#   firewall), the app stays on adb.
#
# Over Wi-Fi the headset and this computer must be on the same network, and the network must let them reach each
# other (some venue and campus networks do not; a phone hotspot both join does). Plug the headset in by USB once
# after each headset restart: Wi-Fi adb has to be switched on over USB (adb tcpip). After that the cable can go.
set -u
MODE=cable
APP=""
args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --wifi) MODE=wifi; shift ;;
        --direct) MODE=direct; APP=${2:?--direct needs the package id of the app}; shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
HOST=${args[0]:?usage: tools/quest_link.sh [--wifi | --direct <package>] <gpu host> [headset:local ...]}
PAIRS=("${args[@]:1}")
[ ${#PAIRS[@]} -eq 0 ] && PAIRS=(8000:8000 8001:8001)
ADB_PORT=5555
EVERY=3
STATE_FILE=${TMPDIR:-/tmp}/quest_link_ip

say() { echo "$(date +%H:%M:%S) $*"; }
# Tags this run's ssh tunnel, so it can be found and replaced without touching other tunnels.
TAG="quest_link_${HOST}_$(printf '%s_' "${PAIRS[@]}" | tr ':' '-')$MODE"
# The tunnel listens on every interface when the headset connects directly, else only on this computer.
BIND=127.0.0.1
[ -n "$APP" ] && BIND=0.0.0.0
APP_FILE="/sdcard/Android/data/$APP/files/server-address.txt"
direct_for=""   # "<serial> <address>" the direct route was last checked for
direct_age=0
restarted_adb=0
# Whether host:port accepts a connection within 2 s (macOS nc ignores -w while connecting, so bash's /dev/tcp
# under timeout where there is one).
port_open() {
    if command -v timeout >/dev/null; then timeout 2 bash -c "exec 3<>/dev/tcp/$1/$2" 2>/dev/null
    else nc -z -G 2 "$1" "$2" 2>/dev/null; fi
}
# Whether adb lists `serial` as a connected device (the serial compared as text, not as a pattern).
listed() { adb devices | awk -v s="$1" 'NR > 1 && $1 == s && $2 == "device" {found = 1} END {exit !found}'; }
local_ports() { for p in "${PAIRS[@]}"; do echo "${p#*:}"; done | sort -u; }

own_tunnel() { pgrep -f "SetEnv=QL=$TAG" >/dev/null; }

# The tunnel is up when our own ssh runs and every local port answers (a port answered by something else, an old
# tunnel or a local server, is not this link).
tunnel_ok() {
    own_tunnel || return 1
    for port in $(local_ports); do
        port_open 127.0.0.1 "$port" || return 1
    done
}

start_tunnel() {
    pkill -f "SetEnv=QL=$TAG" 2>/dev/null
    local forwards=()
    for port in $(local_ports); do forwards+=(-L "$BIND:$port:127.0.0.1:$port"); done
    # Its own connection (not a shared ControlMaster one), so it does not die with other ssh sessions; the
    # trailing SetEnv tag lets the next start find and replace it.
    ssh -f -N -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
        -o ConnectTimeout=10 -o ExitOnForwardFailure=yes -o "SetEnv=QL=$TAG" "${forwards[@]}" "$HOST" 2>/dev/null
}

# The headset by cable: the first USB device.
usb_serial() { adb devices | awk 'NR > 1 && $2 == "device" && $1 !~ /:/ {print $1; found = 1; exit} END {exit !found}'; }

# The headset over Wi-Fi: its address from a USB connection (switching Wi-Fi adb on), else the last one known.
wifi_serial() {
    local usb ip
    usb=$(adb devices | awk 'NR > 1 && $2 == "device" && $1 !~ /:/ {print $1; exit}')
    if [ -n "$usb" ]; then
        ip=$(adb -s "$usb" shell ip -4 addr show wlan0 2>/dev/null | awk '/inet /{sub(/\/.*/, "", $2); print $2; exit}')
        if [ -n "$ip" ] && ! listed "$ip:$ADB_PORT"; then
            adb -s "$usb" tcpip "$ADB_PORT" >/dev/null 2>&1
            sleep 2
        fi
        [ -n "$ip" ] && echo "$ip" > "$STATE_FILE"
    fi
    ip=$(cat "$STATE_FILE" 2>/dev/null)
    [ -z "$ip" ] && return 1
    if ! listed "$ip:$ADB_PORT"; then
        # Asleep or off the network: adb connect would hang, so only try when its port answers.
        port_open "$ip" "$ADB_PORT" || return 1
        adb disconnect "$ip:$ADB_PORT" >/dev/null 2>&1
        local out
        out=$(adb connect "$ip:$ADB_PORT" 2>&1)
        if ! echo "$out" | grep -q "connected to"; then
            # "No route to host" while the port answers: on macOS the adb server was started by an app without
            # Local Network permission (Unity, for one); one started from here has it. Only for that error, and
            # once a run, since a restart cuts off every other adb user (a deploy, logcat).
            echo "$out" | grep -q "No route to host" && [ $restarted_adb -eq 0 ] || return 1
            restarted_adb=1
            say "restarting the adb server (it could not reach the local network)" >&2
            adb kill-server >/dev/null 2>&1
            adb start-server >/dev/null 2>&1
            adb connect "$ip:$ADB_PORT" 2>/dev/null | grep -q "connected to" || return 1
        fi
    fi
    echo "$ip:$ADB_PORT"
}

reverse_ok() {
    local list
    list=$(adb -s "$1" reverse --list 2>/dev/null) || return 1
    for p in "${PAIRS[@]}"; do
        echo "$list" | grep -q "tcp:${p%%:*} tcp:${p#*:}" || return 1
    done
}

set_reverse() {
    for p in "${PAIRS[@]}"; do adb -s "$1" reverse "tcp:${p%%:*}" "tcp:${p#*:}" >/dev/null 2>&1; done
}

# This computer's address on the network the headset is on (the interface its address is routed through).
lan_ip() {
    if command -v ip >/dev/null; then
        ip route get "$1" 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i + 1); exit}}'
    else
        local interface
        interface=$(route -n get "$1" 2>/dev/null | awk '/interface:/ {print $2}')
        [ -n "$interface" ] && ipconfig getifaddr "$interface"
    fi
}

# Whether the headset can open every local port at `address` (a firewall here, or a network that keeps devices
# apart, stops it).
headset_reaches() {
    local p
    for p in "${PAIRS[@]}"; do
        adb -s "$1" shell "nc -w 2 $2 ${p#*:} </dev/null >/dev/null 2>&1 && echo ok" 2>/dev/null | grep -q ok || return 1
    done
}

# Tells the app where to send each port (rewritten every round, so the app sees it is fresh: ServerAddress ignores
# a file 30 s old, which is how the app falls back to adb when this script stops).
write_routes() {
    local p lines=""
    for p in "${PAIRS[@]}"; do lines="$lines${p%%:*} $2:${p#*:}\\n"; done
    adb -s "$1" shell "printf '$lines' > $APP_FILE" 2>/dev/null
}

forget_routes() { [ -n "$APP" ] && [ -n "${1:-}" ] && adb -s "$1" shell "rm -f $APP_FILE" >/dev/null 2>&1; }

last=""
serial=""
trap 'forget_routes "$serial"; say "stopped"; exit 0' INT TERM
say "keeping the headset linked to $HOST (${PAIRS[*]}), $MODE; Ctrl-C stops"
while true; do
    tunnel="up"
    if ! tunnel_ok; then
        start_tunnel
        if tunnel_ok; then tunnel="restarted"
        elif ! own_tunnel; then tunnel="DOWN (is $HOST reachable, and the ports free of other tunnels?)"
        else tunnel="DOWN (is $HOST reachable?)"; fi
    fi
    if [ "$MODE" = cable ]; then serial=$(usb_serial); else serial=$(wifi_serial); fi
    if [ -n "$serial" ]; then
        headset="$serial"
        if reverse_ok "$serial"; then forwards="set"
        else set_reverse "$serial"; reverse_ok "$serial" && forwards="set again" || forwards="FAILED"; fi
        data="via adb over $([ "$MODE" = cable ] && echo USB || echo Wi-Fi)"
        if [ -n "$APP" ]; then
            address=$(lan_ip "${serial%%:*}")
            # Checked again when the headset or address changes, and about once a minute.
            direct_age=$((direct_age + 1))
            if [ "$direct_for" != "$serial $address" ] || [ $direct_age -ge 20 ]; then
                direct_age=0
                if [ -n "$address" ] && headset_reaches "$serial" "$address"; then direct_for="$serial $address"
                else direct_for="no"; forget_routes "$serial"; fi
            fi
            if [ "$direct_for" = "$serial $address" ]; then write_routes "$serial" "$address"; data="direct to $address"
            else data="via adb (the headset cannot reach this computer: firewall, or a network that keeps devices apart?)"; fi
        fi
    else
        if [ "$MODE" = cable ]; then headset="NOT CONNECTED (plugged in? allowed USB debugging?)"
        else headset="NOT CONNECTED (awake? same network? after a restart plug it in once)"; fi
        forwards="-"; data="-"
    fi
    state="tunnel $tunnel | headset $headset | forwards $forwards | data $data"
    # "restarted"/"set again" are one-off events: print them, then compare against the settled wording.
    settled=${state//restarted/up}; settled=${settled//set again/set}
    if [ "$state" != "$settled" ] || [ "$settled" != "$last" ]; then say "$state"; fi
    last=$settled
    sleep "$EVERY"
done
