.PHONY: all build build-prod install uninstall build-linux deps test test-install test-abi check \
	fix perf perf-save perf-lab slowio slowio-real slowio-build tables clean size shaders

APP_NAME := bnknotes

# The same triple as .cargo/config.toml.
TARGET := x86_64-unknown-linux-gnu
VERSION := $(shell grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
TARBALL := $(APP_NAME)-v$(VERSION)-$(TARGET).tar.gz

BUILD_PATH := target/$(TARGET)/release
BIN_DIR := ~/.local/bin
APPS_DIR := ~/.local/share/applications
ICON_DIR := ~/.local/share/icons/hicolor/scalable/apps

# Debian 12's, the oldest a released binary runs on.
GLIBC_FLOOR := 2.36

UCD_PKG := unicode-character-database

all: test build

build:
	cargo build --target $(TARGET)

build-prod:
	cargo build --release --target $(TARGET)

install: build-prod
	install -Dm755 $(BUILD_PATH)/$(APP_NAME) $(BIN_DIR)/$(APP_NAME)
	install -Dm644 assets/$(APP_NAME).desktop $(APPS_DIR)/$(APP_NAME).desktop
	install -Dm644 assets/$(APP_NAME).svg $(ICON_DIR)/$(APP_NAME).svg
	-update-desktop-database $(APPS_DIR)
	@echo "Installed $(APP_NAME) to $(BIN_DIR)/"
	@echo "Installed desktop file to $(APPS_DIR)/"
	@echo "Installed icon to $(ICON_DIR)/"

uninstall:
	rm -f $(BIN_DIR)/$(APP_NAME) $(APPS_DIR)/$(APP_NAME).desktop $(ICON_DIR)/$(APP_NAME).svg
	-update-desktop-database $(APPS_DIR)
	@echo "Removed $(APP_NAME) from $(BIN_DIR)/ and ~/.local/share/"

# install.sh expects this layout.
build-linux: build-prod
	sh .github/scripts/check-abi.sh $(GLIBC_FLOOR) $(BUILD_PATH)/$(APP_NAME)
	rm -rf dist/stage
	mkdir -p dist/stage/icons/hicolor/scalable/apps
	cp $(BUILD_PATH)/$(APP_NAME) dist/stage/$(APP_NAME)
	cp assets/$(APP_NAME).desktop dist/stage/$(APP_NAME).desktop
	cp assets/$(APP_NAME).svg dist/stage/icons/hicolor/scalable/apps/$(APP_NAME).svg
	tar czf dist/$(TARBALL) -C dist/stage .
	rm -rf dist/stage
	cd dist && sha256sum $(TARBALL) > $(TARBALL).sha256
	@echo "Built dist/$(TARBALL), with a .sha256"

# Clippy runs twice: only the shipping build finds code that just the tests use.
test:
	cargo fmt --check
	cargo clippy --all --benches --tests --examples --all-features -- -D clippy::all -D warnings
	cargo clippy -- -D clippy::all -D warnings
	cargo test
	cargo test --lib --features perf-alloc -- dev::perf:: dev::alloc::

test-install:
	sh .github/scripts/test-install.sh

test-abi:
	sh .github/scripts/test-abi.sh

check: test test-install test-abi

fix:
	cargo fmt
	cargo clippy --all --benches --tests --examples --all-features --fix --allow-dirty

shaders:
	glslc -O shaders/quad.vert -o shaders/quad.vert.spv
	glslc -O shaders/quad.frag -o shaders/quad.frag.spv

perf:
	cargo run --release --features perf-alloc -- --perf

perf-save:
	cargo run --release --features perf-alloc -- --perf --save

perf-lab:
	cargo run --release --features perf-alloc -- --perf-lab $(if $(SIZE),--size $(SIZE)) $(CORPUS)

# These run on the GPU: check free video memory first.
LAT_US ?= 10000
SLOWIO_APP := target/$(TARGET)/debug/$(APP_NAME)

slowio-build:
	cargo build --features dev --target $(TARGET)
	mkdir -p target/slowio
	cc -shared -fPIC -O2 -o target/slowio/slowfs.so perf/slowio/slowfs.c -ldl

slowio: slowio-build
	sh perf/slowio/run.sh 0
	cp target/slowio/run/slow.log target/slowio/count.log
	$(SLOWIO_APP) --slowio-report target/slowio/count.log --expect perf/slowio/expect.txt

slowio-real: slowio-build
	sh perf/slowio/run.sh $(LAT_US)
	$(SLOWIO_APP) --slowio-report target/slowio/run/slow.log --against target/slowio/count.log

deps:
	sudo pacman -S --needed --asexplicit $(UCD_PKG)

tables:
	cargo run --release --features dev -- --gen-tables

clean:
	cargo clean

size:
	@echo "Release build:"
	@ls -lh $(BUILD_PATH)/$(APP_NAME) 2>/dev/null || echo "  Not built"
