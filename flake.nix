{
  description = "tiny-rsi: tinygrad JEPA-RSI dev shell (CUDA 13.5 toolchain + ncu + duckdb + uv)";

  # Pinned to the same nixos-26.11 revision used by /etc/nixos (nixpkgs-os) so the
  # store paths are reused locally.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/4d32be5ef474bfdd57d7074c70e61e1f029b62af";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      lib = pkgs.lib;
      cuda = pkgs.cudaPackages_13_5;

      # nsight_compute 2026.4 fix: nixpkgs' autoPatchelf rewrites the RPATH of the
      # shared libraries in target/linux-desktop-glibc_2_11_3-x64/ (the launcher /
      # injection libs that ncu LD_PRELOADs into the profiled process). The relocated
      # ELFs corrupt the protobuf descriptors statically embedded in them, so every
      # `ncu` run aborted with "Check failed: GeneratedDatabase()->Add(...)"
      # (first in TreeLauncherSubreaper, then in the target app). Upstream ships these
      # .so files without RPATH and they only need glibc/libgcc_s plus siblings that
      # the launcher preloads itself, so restore the pristine upstream copies
      # (executables keep their patched ELF interpreter).
      nsightCompute = cuda.nsight_compute.overrideAttrs (old: {
        # Registered in preFixup so it runs *after* autoPatchelfPostFixup.
        preFixup = (old.preFixup or "") + ''
          restorePristineNcuTargetLibs() {
            local t="target/linux-desktop-glibc_2_11_3-x64" f
            for f in "$src/$t"/*.so; do
              install -m755 "$f" "$out/bin/$t/$(basename "$f")"
            done
          }
          postFixupHooks+=(restorePristineNcuTargetLibs)
        '';
      });

      # tinygrad's CPU/host-glue compiler runs `$CC -c --target=x86_64-none-unknown-elf
      # -ffreestanding -nostdlib`; it needs an *unwrapped* clang (gcc rejects --target,
      # the Nix cc-wrapper injects hardening such as -fstack-protector => unresolved
      # __stack_chk_guard in tinygrad's ELF loader).
      clangUnwrapped = pkgs.llvmPackages.clang-unwrapped;

      # All useful outputs (bin/include/lib) of each CUDA component, excluding
      # the `stubs` output whose libcuda.so stub could shadow the real driver.
      allOutputs = p:
        map (o: p.${o}) (lib.filter (o: !(lib.elem o [ "stubs" "static" "doc" ])) (p.outputs or [ "out" ]));

      cudaPath = pkgs.symlinkJoin {
        name = "cuda-13.5-merged";
        paths = lib.concatMap allOutputs [
          cuda.cuda_nvrtc
          cuda.cuda_cudart
          cuda.cuda_nvcc
          cuda.cccl
          nsightCompute
        ];
      };
    in
    {
      packages.${system} = { inherit cudaPath nsightCompute; };

      devShells.${system}.default = pkgs.mkShellNoCC {
        name = "tiny-rsi";
        packages = [
          cudaPath
          clangUnwrapped
          pkgs.duckdb
          pkgs.uv
          pkgs.python312
          pkgs.git
        ];
        hardeningDisable = [ "all" ];
        shellHook = ''
          export CC=${clangUnwrapped}/bin/clang
          export NIX_HARDENING_ENABLE=""
          export CUDA_PATH=${cudaPath}
          export CUDA_HOME=${cudaPath}
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${cudaPath}/lib:${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:''${LD_LIBRARY_PATH:-}"
          # tinygrad compiles host-side launch glue with clang and dlopens glibc via LIBC_PATH
          export LIBC_PATH="${pkgs.glibc}/lib/libc.so.6"
          export UV_PYTHON_DOWNLOADS=never
          export UV_PYTHON=${pkgs.python312}/bin/python3.12
        '';
      };
    };
}
