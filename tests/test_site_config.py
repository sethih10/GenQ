from pathlib import Path

from litbench.site_config import SiteConfig

REPO_ROOT = Path(__file__).parent.parent


def test_lumi_yaml_loads():
    site = SiteConfig.load(REPO_ROOT / "site" / "lumi.yaml")
    assert site.name == "lumi"
    assert site.gcds_per_node == 8
    assert site.partitions.small == "small-g"
    assert site.partitions.full == "standard-g"
