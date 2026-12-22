#!/bin/sh
# Play the slow-storage scenario into the debug build under the latency shim, in
# a headless compositor. The shim's log ends up in target/slowio/run/slow.log.
#
# Usage: perf/slowio/run.sh LAT_US
#   LAT_US  microseconds slept per storage round trip; 0 counts without sleeping.
#   SLOWIO_EXTRA_PREFIXES  more label=/path pairs; other=/ labels every call.
#
# Needs labwc, grim, wl-copy and the build make slowio does first.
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
mkdir -p "$run/xdg" "$run/shots" "$run/bin" "$run/slowcat" "$config"
chmod 700 "$run/xdg"
# The editor's link opener, which records what it was asked to open.
printf '#!/bin/sh\nprintf "%%s\\n" "$1" >> "%s"\n' "$run/opened" > "$run/bin/xdg-open"
chmod 755 "$run/bin/xdg-open"
# The cat wl-copy serves a paste with: the first 4 bytes, then the rest a second
# later, a clipboard owner that sends slowly.
cat > "$run/slowcat/cat" <<'SLOWCAT'
#!/bin/sh
if [ $# -gt 0 ]; then exec < "$1"; fi
dd bs=4 count=1 2>/dev/null
sleep 1
exec /usr/bin/cat
SLOWCAT
chmod 755 "$run/slowcat/cat"
"$app" --slowio-vault "$vault"
"$app" --slowio-vault "$small" --small
printf 'vault %s\nvault %s\n' "$vault" "$small" > "$config/config"

export XDG_RUNTIME_DIR="$run/xdg" HOME="$run/home" XDG_CONFIG_HOME="$run/home/.config"
export SLOWFS_LOG="$run/slow.log"
unset WAYLAND_DISPLAY DISPLAY

compositor=
editor=
# Start the compositor and the editor, marking the step named $1. Any further
# arguments go to the editor.
up() {
	step=$1
	shift
	# A socket left by a compositor that was killed is not the new one's.
	rm -f "$run/xdg/wayland-0" "$run/xdg/wayland-0.lock"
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
	"$app" --slowio-drive mark "$step"
	(cd "$run" && LD_PRELOAD="$root/target/slowio/slowfs.so" SLOWFS_LAT_US="$lat" \
		SLOWFS_PREFIXES="vault=$vault,small=$small,config=$config,fonts=/usr/share/fonts${SLOWIO_EXTRA_PREFIXES:+,$SLOWIO_EXTRA_PREFIXES}" \
		PATH="$run/bin:$PATH" exec "$app" "$@") >> "$run/app.log" 2>&1 &
	editor=$!
	"$app" --slowio-drive quiet
}
# Wait for the editor to end on its own, for at most 30 s, and fail the run when
# it did not end well.
gone() {
	tries=0
	while kill -0 "$editor" 2>/dev/null; do
		tries=$((tries + 1))
		if [ "$tries" -gt 600 ]; then
			echo "the editor did not quit; see $run/app.log" >&2
			exit 1
		fi
		sleep 0.05
	done
	status=0
	wait "$editor" || status=$?
	editor=
	if [ "$status" -ne 0 ]; then
		echo "the editor quit with status $status; see $run/app.log" >&2
		exit 1
	fi
}
# Stop process $1 and wait until it is gone: asked to end, and killed if it has
# not after 5 s.
stop() {
	kill "$1" 2>/dev/null || return 0
	tries=0
	while kill -0 "$1" 2>/dev/null; do
		tries=$((tries + 1))
		if [ "$tries" -gt 100 ]; then
			kill -9 "$1" 2>/dev/null || true
			break
		fi
		sleep 0.05
	done
	wait "$1" 2>/dev/null || true
}
# Stop the editor and the compositor and wait for both to be gone, so the next
# compositor does not find the last one's socket and the log has one writer.
down() {
	if [ -n "$editor" ]; then
		stop "$editor"
		editor=
	fi
	if [ -n "$compositor" ]; then
		stop "$compositor"
		compositor=
	fi
}
# A signal ends the script through its exit, so the compositor and the editor are
# stopped then too.
trap down EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

up launch "$vault/Home.md"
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

up "relaunch with the saved session" "$vault/Home.md"
grim "$run/shots/09-relaunch.png"
# Two more notes of the open folder as tabs, and the window closed right after a
# keystroke, so the close finds a save to wait for.
"$app" --slowio-drive \
	move 640 400 click 640 600 quiet \
	mark "open two more notes from the tree" click 150 159 quiet click 150 185 quiet \
	sh "grim $run/shots/10-tabs.png" \
	mark "quit with a save waiting" type "z" tap f2 quiet
gone
down

# A file: link at the end of Home, for the last session to click.
printf '\n[the photo](file://%s/photo.png)\n\nEnd.\n' "$vault" >> "$vault/Home.md"
up "relaunch with the saved tabs"
grim "$run/shots/11-saved-tabs.png"
# Edit the tree, paste a picture and slowly sent text, and follow the file: link
# in Home, checking each step on disk. The picture adds an attachments folder at
# the top of the tree, which moves the rows below it down by one.
topic="$vault/Notes/Area 01/Topic 01"
"$app" --slowio-drive \
	move 640 400 click 640 600 quiet \
	mark "tree: new note" rclick 136 133 quiet click 160 152 quiet \
	type "A new note" tap enter quiet \
	sh "test -f '$topic/A new note.md'" \
	sh "wl-copy --type image/png < '$vault/Assets/Batch 1500/diagram.png' 2>/dev/null" \
	mark "paste a picture" click 550 300 quiet ctrl v quiet \
	sh "grim $run/shots/12-paste.png" \
	sh "ls '$vault/attachments/Pasted image '*.png > /dev/null" \
	sh "PATH='$run/slowcat:$PATH' wl-copy ' sent slowly' 2>/dev/null" \
	mark "paste text from a slow sender" ctrl v type "x" quiet \
	mark "select all, for another program to read" ctrl a quiet \
	sh "wl-paste --primary | grep -q ' sent slowlyx'" \
	sh "PATH='$run/slowcat:$PATH' wl-copy --primary ' by click' 2>/dev/null" \
	mark "middle-click text from a slow sender" mclick 550 300 type "y" quiet \
	mark "tree: rename" rclick 150 185 quiet click 180 261 quiet \
	type "B renamed" tap enter quiet \
	sh "test -f '$topic/B renamed.md' && test ! -e '$topic/A new note.md'" \
	mark "tree: drag a note onto a folder" press 150 185 move 150 175 move 130 150 \
	move 110 134 release 110 133 quiet \
	sh "grim $run/shots/13-moved.png" \
	sh "grep -q 'Pasted image' '$vault/Notes/Area 01/B renamed.md'" \
	sh "grep -q ' sent slowlyx' '$vault/Notes/Area 01/B renamed.md'" \
	sh "grep -q ' by clicky' '$vault/Notes/Area 01/B renamed.md'" \
	mark "switch to the tab with the link" click 343 17 quiet \
	mark "click a file: link" click 386 434 quiet \
	sh "grep -qx 'file://$vault/photo.png' '$run/opened'"
down

# The config names the big vault through a link and the session remembers its
# real path. The window moves to the real vault once the link resolves, and a
# quit leaves the link's path out of the session.
mkdir "$run/links"
ln -s "$vault" "$run/links/vault"
printf 'vault %s\nvault %s\n' "$run/links/vault" "$small" > "$config/config"
extra=${SLOWIO_EXTRA_PREFIXES:-}
SLOWIO_EXTRA_PREFIXES="links=$run/links${extra:+,$extra}"
up "relaunch through a link to the vault"
"$app" --slowio-drive \
	move 640 400 click 640 600 quiet sh "grim $run/shots/14-link.png" \
	mark "quit after the link resolved" tap f2 quiet
gone
down
if grep -aq "$run/links" "$config/state.bin"; then
	echo "the session remembers the vault by its link" >&2
	exit 1
fi
trap - EXIT
echo "log: $run/slow.log"
