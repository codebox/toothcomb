from videoexport.cache import JsonCache


def test_cache_round_trip(tmp_path):
    cache = JsonCache(tmp_path / "cache")
    key = cache.key("a", "b")
    assert cache.get(key) is None
    cache.put(key, {"words": [["hi", 0.1, 0.2]]})
    assert JsonCache(tmp_path / "cache").get(key) == {"words": [["hi", 0.1, 0.2]]}


def test_cache_key_differs_by_part(tmp_path):
    cache = JsonCache(tmp_path)
    assert cache.key("a", "b") != cache.key("a", "c")
    assert cache.key("ab", "c") != cache.key("a", "bc")
    assert cache.key("a", "b") == cache.key("a", "b")
