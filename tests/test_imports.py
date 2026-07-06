def test_import_manners_core():
    import stars.manners.core as manners

    assert manners.CFConfig is not None
    assert callable(manners.run_all_nested_epochs)
    assert sorted(manners.BACKBONES) == [
        "dcnv2",
        "fttransformer",
        "grace_ae",
        "mlp",
        "resmlp",
    ]


def test_import_socnav_core():
    import stars.socnav.core as socnav

    assert socnav.RunConfig is not None
    assert callable(socnav.run_nested_cv)
