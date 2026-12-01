"""Compatibility entry point for archived Step58 commands."""

import sys

import stage1_codec


if __name__ == "__main__":
    stage1_codec.main()
else:
    sys.modules[__name__] = stage1_codec
