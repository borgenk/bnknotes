#!/bin/sh
# Play the slow-storage scenario into the debug build under the latency shim, in
# a headless compositor. The shim's log ends up in target/slowio/run/slow.log.
#
# Usage: perf/slowio/run.sh LAT_US
#   LAT_US  microseconds slept per storage round trip; 0 counts without sleeping.
#   SLOWIO_EXTRA_PREFIXES  more label=/path pairs; other=/ labels every call.
#
# Needs labwc, grim and the build make slowio does first.
set -eu
cd "$(dirname "$0")/../.."
root=$(pwd -P)
lat=${1:-0}

app=$root/target/x86_64-unknown-linux-gnu/debug/bnknotes
run=$root/target/slowio/run
vault=$root/target/slowio/vault
small=$root/target/slowio/small
config=$run/home/.config/bnknotes

rm -rf target/slowio/run target/slowio/vault target/slowio/small
mkdir -p "$run/xdg" "$run/shots" "$config"
chmod 700 "$run/xdg"
"$app" --slowio-vault "$vault"
"$app" --slowio-vault "$small" --small
printf 'vault %s\nvault %s\n' "$vault" "$small" > "$config/config"

export XDG_RUNTIME_DIR="$run/xdg" HOME="$run/home" XDG_CONFIG_HOME="$run/home/.config"
export SLOWFS_LOG="$run/slow.log"
unset WAYLAND_DISPLAY DISPLAY

compositor=
editor=
up() {
	WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 \
		labwc -C perf/slowio/labwc > "$run/labwc.log" 2>&1 &
	compositor=$!
	tries=0
	until [ -S "$run/xdg/wayland-0" ]; do
		tries=$((tries + 1))
		if [ "$tries" -gt 100 ]; then
			echo "the compositor did not start; see $run/labwc.log" >&2
			exit 1
		fi
		sleep 0.05
	done
	export WAYLAND_DISPLAY=wayland-0
	"$app" --slowio-drive mark "$1"
	(cd "$run" && LD_PRELOAD="$root/target/slowio/slowfs.so" SLOWFS_LAT_US="$lat" \
		SLOWFS_PREFIXES="vault=$vault,small=$small,config=$config,fonts=/usr/share/fonts${SLOWIO_EXTRA_PREFIXES:+,$SLOWIO_EXTRA_PREFIXES}" \
		exec "$app" "$vault/Home.md") > "$run/app.log" 2>&1 &
	editor=$!
	"$app" --slowio-drive quiet
}
down() {
	kill "$editor" 2>/dev/null || true
	sleep 0.5
	kill "$compositor" 2>/dev/null || true
	sleep 0.5
}
trap down EXIT

up launch
# A fresh virtual pointer drops its first click, so the run starts with a move and
# a click in the editor.
"$app" --slowio-drive \
	move 640 400 click 640 600 quiet sh "grim $run/shots/01-launch.png" \
	mark "tree: open Notes (40 folders)" click 100 81 quiet \
	mark "tree: open Area 01 (50 folders)" click 110 107 quiet \
	mark "tree: open Topic 01 (50 notes)" click 120 133 quiet \
	sh "grim $run/shots/02-tree.png" \
	mark "open a note (with a 6 MB photo) from the tree" click 150 159 quiet \
	mark "click into the note" click 600 690 quiet \
	mark "type 12 characters" type " hello world" quiet \
	mark "autosave after typing" sleep 2500 quiet \
	mark "save with Ctrl+S" type "x" ctrl s quiet \
	sh "grim $run/shots/03-note.png" \
	mark "tree filter off (hide folders without notes)" click 73 700 quiet \
	sh "grim $run/shots/04-filter.png" \
	mark "tree filter on" click 73 700 quiet \
	mark "vault search: Ctrl+Shift+F and type" ctrlshift f type "lantern" quiet \
	sh "grim $run/shots/05-search.png" \
	mark "vault search: close" tap esc quiet \
	mark "outside: new note in an open folder" \
	sh "echo '# Fresh' > '$vault/Notes/Area 01/Topic 01/Fresh.md'" quiet \
	mark "outside: new folder with a note" \
	sh "mkdir '$vault/Notes/Area 02/New topic' && echo '# A' > '$vault/Notes/Area 02/New topic/a.md'" quiet \
	mark "outside: rename the open note" \
	sh "mv '$vault/Notes/Area 01/Topic 01/Note 000001.md' '$vault/Notes/Area 01/Topic 01/Renamed.md'" quiet \
	mark "outside: 200 new notes in one folder" \
	sh "for i in \$(seq 1 200); do echo x > '$vault/Notes/Area 01/Topic 02/Burst '\$i.md; done" quiet \
	mark "outside: copy a folder of 50 folders and 2500 notes" \
	sh "cp -r '$vault/Notes/Area 03' '$vault/Notes/Area 03 copy'" quiet \
	sh "grim $run/shots/06-outside.png" \
	mark "close the tab with Ctrl+W" ctrl w quiet \
	mark "switch to the small vault" click 25 101 quiet \
	sh "grim $run/shots/07-small.png" \
	mark "switch back to the big vault" click 25 59 quiet \
	sh "grim $run/shots/08-back.png"
down

up "relaunch with the saved session"
grim "$run/shots/09-relaunch.png"
down
trap - EXIT
echo "log: $run/slow.log"
