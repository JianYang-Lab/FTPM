######################################################
## FTPM_cancer_4096_pan-caner.py
## Author: Shuhua Chen
## Version: 1.0
## GPU VRAM >= 80GB
######################################################
"""Per-cancer nested CV for ftpm_cancer_4096."""


def main(argv=None):
    from FTPM_nested_cv import run_variant

    run_variant("ftpm_cancer_4096", argv, pan_cancer=True)


if __name__ == "__main__":
    main()
