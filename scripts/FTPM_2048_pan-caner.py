######################################################
## FTPM_2048_pan-caner.py
## Author: Shuhua Chen
## Version: 1.0
## GPU VRAM >= 40GB
######################################################
"""Per-cancer nested CV for ftpm_v1_2048."""


def main(argv=None):
    from FTPM_nested_cv import run_variant

    run_variant("ftpm_v1_2048", argv, pan_cancer=True)


if __name__ == "__main__":
    main()
