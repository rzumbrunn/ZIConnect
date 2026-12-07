{
  description = "uv-managed Python project";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        libs = with pkgs; [
          stdenv.cc.cc.lib
          zlib
          openssl
          libffi
          glibc
          libxml2
          libxslt
          glib
          dbus
          freetype
          fontconfig
          libGL
          libxkbcommon
          wayland
          zstd
          libx11
          libxau
          libxcomposite
          libxcursor
          libxdamage
          libxdmcp
          libxext
          libxfixes
          libxi
          libxinerama
          libxrandr
          libxrender
          libice
          libsm
          libxcb
          libxcb-cursor
          libxcb-image
          libxcb-keysyms
          libxcb-render-util
          libxcb-util
          libxcb-wm
        ];
        libPath = pkgs.lib.makeLibraryPath libs;
      in {
        devShells.default = pkgs.mkShell {
          packages = [ pkgs.uv ];
          env.NIX_LD = pkgs.stdenv.cc.bintools.dynamicLinker;
          env.NIX_LD_LIBRARY_PATH = libPath;
          shellHook = ''
            unset QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH
          '';
          # Don't set LD_LIBRARY_PATH here: on non-NixOS Linux it forces the host's
          # dynamic linker to load Nix's glibc and crashes Python. nix-ld reads
          # NIX_LD_LIBRARY_PATH instead, so the shim gets the libraries either way.
        };
      });
}