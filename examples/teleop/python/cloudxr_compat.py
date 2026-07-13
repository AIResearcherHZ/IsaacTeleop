import argparse
import contextlib
from pathlib import Path

from isaacteleop.cloudxr import CloudXRLauncher as _CloudXRLauncher


class CloudXRLauncher(_CloudXRLauncher):
    @staticmethod
    def add_launcher_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--launch-cloudxr-runtime",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Launch the CloudXR runtime and WSS proxy (default: true)",
        )
        parser.add_argument(
            "--cloudxr-install-dir",
            type=str,
            default="~/.cloudxr",
            help="CloudXR runtime install directory",
        )
        parser.add_argument(
            "--cloudxr-env-config",
            type=str,
            default=None,
            help="Path to CloudXR env config file",
        )
        parser.add_argument(
            "--accept-eula",
            action="store_true",
            help="Accept the CloudXR EULA",
        )

    @staticmethod
    def launch_context(
        args: argparse.Namespace,
        *,
        install_dir: str | None = None,
        env_config: str | Path | None = None,
        accept_eula: bool | None = None,
        setup_oob: bool = False,
        usb_local: bool = False,
        host_client: bool = False,
    ) -> contextlib.AbstractContextManager["CloudXRLauncher | None"]:
        if not args.launch_cloudxr_runtime:
            return contextlib.nullcontext(None)
        return CloudXRLauncher(
            install_dir=(
                install_dir
                if install_dir is not None
                else getattr(args, "cloudxr_install_dir", "~/.cloudxr")
            ),
            env_config=(
                env_config
                if env_config is not None
                else getattr(args, "cloudxr_env_config", None)
            ),
            accept_eula=(
                accept_eula
                if accept_eula is not None
                else bool(getattr(args, "accept_eula", False))
            ),
            setup_oob=setup_oob,
            usb_local=usb_local,
            host_client=host_client,
        )
