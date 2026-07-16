import subprocess

from . import __version__


def _git_revision():
    """Short commit hash of the working tree, '+' if dirty. Returns None
    outside a git checkout (e.g. an installed sdist), in which case the
    banner just omits the revision line."""
    try:
        rev = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=__file__.rsplit('/', 2)[0], stderr=subprocess.DEVNULL,
            text=True).strip()
        # -uno: ignore untracked files. This repo deliberately keeps untracked
        # scratch (diagnostics/, src/unused_testing/, local scripts), so
        # counting those would mark every tree dirty and make '+' meaningless.
        # '+' must mean "tracked sources differ from this commit".
        dirty = subprocess.check_output(
            ['git', 'status', '--porcelain', '-uno'],
            cwd=__file__.rsplit('/', 2)[0], stderr=subprocess.DEVNULL,
            text=True).strip()
        return rev + ('+' if dirty else '')
    except Exception:
        return None


def print_banner():
    """Print the MGME ASCII art banner."""
    banner = """
    ███╗   ███╗ ██████╗ ███╗   ███╗███████╗
    ████╗ ████║██╔════╝ ████╗ ████║██╔════╝
    ██╔████╔██║██║  ███╗██╔████╔██║█████╗
    ██║╚██╔╝██║██║   ██║██║╚██╔╝██║██╔══╝
    ██║ ╚═╝ ██║╚██████╔╝██║ ╚═╝ ██║███████╗
    ╚═╝     ╚═╝ ╚═════╝ ╚═╝     ╚═╝╚══════╝
    """
    print("\n" + banner)  # Add extra newline at start
    print("\tMulti-Group Maximum Entropy: Translational Non-Equilibrium")  # Indent with tab
    print("\t" + "=" * 40)  # Indent the separator
    print()  # Add blank line at end
    print(f'Version: {__version__}')
    rev = _git_revision()
    if rev is not None:
        print(f'Revision: {rev}')
    print('Author: Anthony Chang')
    print()
