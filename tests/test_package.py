import weather_mlp


def test_package_exposes_version() -> None:
    assert weather_mlp.__version__ == "0.1.0"
