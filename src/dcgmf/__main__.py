"""Allow ``python -m dcgmf ...`` as another way to run the command ``dcgmf``."""

import sys

from .cli import main

# Worker processes import this file again under another name. The check keeps them from
# starting a second calculation.
if __name__ == "__main__":
    sys.exit(main())
