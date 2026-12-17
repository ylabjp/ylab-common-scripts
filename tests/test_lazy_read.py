"""遅延読み出しが本当に遅延であること、そして後始末ができること。

大きな画像を扱うので、「遅延のつもりで実体化していた」は静かに効く —— 動くが
メモリを食い、気づくのは落ちたときになる。ここでは **画素を読んでいないこと**
を、dask のグラフがある/`compute` を呼ぶまで値が出ないことで確かめる。
"""
import numpy as np
import pytest
import tifffile

from ylabcommon.bioio.core.dim_order import to_tczyx
from ylabcommon.bioio.core.lazy_read import (
    close_lazy_readers,
    open_lazy_reader_count,
    open_lazy_readers,
    read_lazy_tczyx,
)


def _write(path, data, axes):
    with tifffile.TiffWriter(str(path), ome=True) as tif:
        tif.write(data, metadata={"axes": axes}, photometric="minisblack")
    return path


@pytest.fixture
def zcyx_file(tmp_path):
    """Z=3, C=2。各 (z, c) に見分けのつく値。"""
    data = np.zeros((1, 2, 3, 8, 6), np.uint16)  # TCZYX for the writer
    for c in range(2):
        for z in range(3):
            data[0, c, z] = 10 * z + c
    path = _write(tmp_path / "stack.ome.tif", data, "TCZYX")
    yield path
    close_lazy_readers(path)


def test_it_comes_back_lazy(zcyx_file):
    """dask 配列であること —— numpy が返っていたら全部 RAM に載っている。"""
    array = read_lazy_tczyx(zcyx_file)

    assert type(array).__module__.startswith("dask.")
    assert hasattr(array, "compute")


def test_the_shape_is_canonical(zcyx_file):
    array = read_lazy_tczyx(zcyx_file)

    assert array.shape == (1, 2, 3, 8, 6)  # TCZYX


def test_pixels_are_right_once_computed(zcyx_file):
    array = read_lazy_tczyx(zcyx_file)

    for c in range(2):
        for z in range(3):
            assert np.all(np.asarray(array[0, c, z]) == 10 * z + c)


def _bytes_read(work):
    """``work`` を走らせる間にファイルから読んだバイト数。

    面の枚数ではなく**バイト数**を数える。zarr ストア経由の読み出しは
    ``TiffPage.asarray`` を通らないので、そこに印を付けても 0 になる (実測)。
    """
    total = []
    original = tifffile.FileHandle.read

    def counting(self, size=-1):
        data = original(self, size)
        total.append(len(data))
        return data

    tifffile.FileHandle.read = counting
    try:
        work()
    finally:
        tifffile.FileHandle.read = original
    return sum(total)


def test_a_slice_does_not_read_the_whole_stack(tmp_path):
    """1 面だけ求めたら、1 面ぶんしか読まないこと。

    これが遅延の効き目そのもの。実体で読む経路 (``tifffile.imread``) は形に
    関係なく全部読むので、ここが崩れたら遅延になっていない。
    """
    data = np.random.randint(0, 4096, (1, 2, 3, 256, 256), np.uint16)  # 6 面
    path = _write(tmp_path / "big.ome.tif", data, "TCZYX")
    try:
        array = read_lazy_tczyx(path)

        one_plane = _bytes_read(lambda: np.asarray(array[0, 0, 0]))
        whole = _bytes_read(lambda: np.asarray(array))

        # 6 面のうち 1 面。端数を見込んでも 1/4 を超えていたら読み過ぎ。
        assert one_plane < whole / 4
        assert one_plane >= 256 * 256 * 2  # 少なくともその 1 面は読んでいる
    finally:
        close_lazy_readers(path)


def test_a_squeezed_axis_comes_back(tmp_path):
    """tifffile は大きさ 1 の軸を落とす。正準レイアウトでは戻っていること。"""
    path = _write(tmp_path / "single.ome.tif", np.zeros((8, 6), np.uint16), "YX")
    try:
        array = read_lazy_tczyx(path)
        assert array.shape == (1, 1, 1, 8, 6)
    finally:
        close_lazy_readers(path)


def test_a_real_time_series_reads(tmp_path):
    """T>1 がそのまま読めること —— slice-analysis が扱うのはこれ。"""
    data = np.zeros((3, 1, 1, 8, 6), np.uint16)
    for t in range(3):
        data[t] = t
    path = _write(tmp_path / "movie.ome.tif", data, "TCZYX")
    try:
        array = read_lazy_tczyx(path)

        assert array.shape == (3, 1, 1, 8, 6)
        for t in range(3):
            assert np.all(np.asarray(array[t]) == t)
    finally:
        close_lazy_readers(path)


def test_a_file_that_is_not_a_tiff_gives_none(tmp_path):
    path = tmp_path / "notatiff.tif"
    path.write_bytes(b"this is not a tiff")

    assert read_lazy_tczyx(path) is None


def test_a_refused_file_leaves_no_handle_open(tmp_path):
    """返さないのにハンドルだけ残ると、そのファイルは二度と上書きできない。

    Windows は開かれているファイルを置き換えられない (slice-analysis が実機で
    踏んだ ``PermissionError [WinError 5]``)。RGB は正準レイアウトへ置けないので、
    断られる側の例として使う。
    """
    path = tmp_path / "rgb.tif"
    tifffile.imwrite(str(path), np.zeros((8, 6, 3), np.uint8), photometric="rgb")

    assert read_lazy_tczyx(path) is None
    assert open_lazy_reader_count(path) == 0


def test_handles_are_tracked_and_closeable(zcyx_file):
    read_lazy_tczyx(zcyx_file)
    read_lazy_tczyx(zcyx_file)

    assert open_lazy_reader_count(zcyx_file) == 2
    assert close_lazy_readers(zcyx_file) == 2
    assert open_lazy_reader_count(zcyx_file) == 0


def test_to_tczyx_does_not_materialise_a_lazy_array():
    """``to_tczyx`` 自身が実体化しないこと。

    ``np.asarray`` を 1 つ挟むだけで、遅延で読んだ意味が消える。静かに効くので
    ここで留める。
    """
    import dask.array as da

    got = to_tczyx(da.zeros((3, 2, 8, 6), dtype="uint16"), "ZCYX")

    assert type(got).__module__.startswith("dask.")
    assert got.shape == (1, 2, 3, 8, 6)


def test_the_handles_themselves_are_reachable(zcyx_file):
    """閉じたかを確かめたい側は、数ではなくハンドルが要ることがある。

    ファイルを置き換えたあと、古い inode を指したままの記述子は新しい宛先と
    一致しないので、``/proc/self/fd`` を数えると **閉じていなくても 0 に見える**。
    slice-analysis の上書きテストがまさにそこを見ている。
    """
    read_lazy_tczyx(zcyx_file)

    handles = open_lazy_readers(zcyx_file)

    assert len(handles) == 1
    assert handles[0].filehandle.closed is False

    close_lazy_readers(zcyx_file)

    assert handles[0].filehandle.closed is True
    assert open_lazy_readers(zcyx_file) == []


def test_the_returned_list_is_a_copy(zcyx_file):
    """返した列を触っても帳簿は変わらないこと。閉じるのは close_lazy_readers。"""
    read_lazy_tczyx(zcyx_file)

    open_lazy_readers(zcyx_file).clear()

    assert open_lazy_reader_count(zcyx_file) == 1


# ---- 読み出しの並列: TIFF のセグメント 1 つ = 1 チャンク ------------------------

def _write_tczyx(path, data, **options):
    """``data`` (TCZYX) を OME-TIFF に書く。``options`` は tifffile の書き方。"""
    with tifffile.TiffWriter(str(path), ome=True,
                             byteorder=options.pop("byteorder", "<")) as tif:
        tif.write(data, metadata={"axes": "TCZYX"}, photometric="minisblack", **options)
    return path


#: 300 x 200 の面を、端のセグメントが半端になる切り方で書く。
LAYOUTS = {
    # 最後の strip が短い (300 = 64 * 4 + 44)
    "zlib strips": dict(compression="zlib", rowsperstrip=64),
    # 下と右の tile が画像の外にはみ出す (300 x 200 を 64 x 48 で)
    "zlib tiles": dict(compression="zlib", tile=(64, 48)),
    # 画素が切れ目なく並ぶ系列 (tifffile の series.dataoffset がある)
    "uncompressed": dict(),
    "big-endian zlib": dict(compression="zlib", byteorder=">"),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_reads_the_pixels_tifffile_reads(tmp_path, layout):
    """セグメントの位置を自前で引いているので、切り方ごとに tifffile と突き合わせる。"""
    data = np.random.default_rng(0).integers(0, 4096, (2, 3, 4, 300, 200), dtype=np.uint16)
    path = _write_tczyx(tmp_path / "volume.ome.tif", data, **LAYOUTS[layout])
    try:
        got = np.asarray(read_lazy_tczyx(path))
    finally:
        close_lazy_readers(path)

    assert got.dtype == np.uint16  # ビッグエンディアンも計算機の並びで返す
    assert np.array_equal(got, tifffile.imread(path))
    assert np.array_equal(got, data)


def test_an_imagej_stack_with_one_ifd_reads(tmp_path):
    """IFD が先頭の 1 つしかない ImageJ の stack (truncate) も読めること。

    2 枚目以降のページはファイルに無く、1 枚目の位置からページの大きさずつ
    ずらして読む。
    """
    data = np.random.default_rng(1).integers(0, 4096, (2, 4, 3, 30, 20), dtype=np.uint16)
    path = tmp_path / "hyperstack.tif"
    tifffile.imwrite(str(path), data, imagej=True, metadata={"axes": "TZCYX"}, truncate=True)
    try:
        got = np.asarray(read_lazy_tczyx(path))
    finally:
        close_lazy_readers(path)

    assert np.array_equal(got, data.transpose(0, 2, 1, 3, 4))


@pytest.mark.parametrize("layout, rows, cols", [
    ("zlib strips", (64, 64, 64, 64, 44), (200,)),
    ("zlib tiles", (64, 64, 64, 64, 44), (48, 48, 48, 48, 8)),
])
def test_the_chunks_are_the_tiff_segments(tmp_path, layout, rows, cols):
    """チャンクの切れ目が TIFF のセグメントの切れ目であること。

    以前の zarr 経由の読み方と同じ切れ目なので、この配列から先の dask の計算
    (チャンクごとの和や平均) は以前と同じ順で足し合わされ、同じ値になる。
    """
    data = np.zeros((2, 3, 4, 300, 200), np.uint16)
    path = _write_tczyx(tmp_path / "volume.ome.tif", data, **LAYOUTS[layout])
    try:
        array = read_lazy_tczyx(path)
    finally:
        close_lazy_readers(path)

    assert array.chunks == ((1, 1), (1, 1, 1), (1, 1, 1, 1), rows, cols)


def test_an_empty_segment_reads_as_the_page_nodata(tmp_path):
    """バイト数 0 のセグメントは、ページの nodata (既定 0) で埋めて返すこと。

    以前の zarr 経由の読み方と同じ扱い。``tifffile.imread`` はこの形を読めない
    (位置が残っているので 0 バイトを復号しにいって落ちる、tifffile 2026.3.3 実測)。
    """
    data = np.arange(2 * 128 * 96, dtype=np.uint16).reshape(1, 1, 2, 128, 96) + 1
    path = _write_tczyx(tmp_path / "sparse.ome.tif", data, compression="zlib", tile=(64, 48))
    with tifffile.TiffFile(str(path), mode="r+b") as tif:
        tag = tif.pages[1].tags["TileByteCounts"]
        counts = list(tag.value)
        counts[1] = 0  # 2 面目の右上の tile
        tag.overwrite(counts)
    try:
        got = np.asarray(read_lazy_tczyx(path))
    finally:
        close_lazy_readers(path)

    expected = data.copy()
    expected[0, 0, 1, :64, 48:] = 0
    assert np.array_equal(got, expected)


def test_a_multifile_ome_reads_its_siblings(tmp_path):
    """兄弟ファイルにまたがる OME も、兄弟の面を読むこと。

    tifffile は兄弟を開いて面の一覧を作ったあと閉じる。読むときに開き直す
    必要がある (tifffile の zarr ストアと同じく ``FileCache`` が開き直す)。
    """
    from ome_multifile_fixture import write_ome_master

    names = [f"ChanA_001_001_001_{t:03d}.tif" for t in range(1, 7)]
    for t, name in enumerate(names, 1):
        tifffile.imwrite(tmp_path / name, np.full((8, 8), t, np.uint16))
    master = tmp_path / names[3]
    write_ome_master(master, names, len(names))
    try:
        got = np.asarray(read_lazy_tczyx(master))
    finally:
        close_lazy_readers(master)

    assert got.shape == (6, 1, 1, 8, 8)
    for t in range(6):
        assert np.all(got[t] == t + 1)


def test_segments_are_decoded_in_parallel(tmp_path, monkeypatch):
    """2 つのセグメントの復号が同時に走ること。

    以前の zarr 経由の読み方は、復号を zarr のイベントループのスレッド 1 本で
    順に行っていた (dask のスレッド数に関係なく 1 コア)。ここでは復号の入口で
    2 つがそろうまで待たせる。復号を順に行う読み方 (錠の中で復号するものも
    含む) では、1 つ目が待ったまま 2 つ目が始まらず、時間切れで落ちる。
    """
    import threading

    import dask

    data = np.random.default_rng(2).integers(0, 4096, (1, 1, 1, 128, 64), dtype=np.uint16)
    path = _write_tczyx(tmp_path / "two_strips.ome.tif", data,
                        compression="zlib", rowsperstrip=64)

    both_decoding = threading.Barrier(2, timeout=10)
    original = tifffile.TiffPage.decode  # functools.cached_property

    def decode(page):
        decode_segment = original.func(page)

        def waiting(*args, **kwargs):
            both_decoding.wait()
            return decode_segment(*args, **kwargs)
        return waiting

    monkeypatch.setattr(tifffile.TiffPage, "decode", property(decode))
    try:
        array = read_lazy_tczyx(path)
        assert array.numblocks == (1, 1, 1, 2, 1)
        with dask.config.set(scheduler="threads", num_workers=2):
            got = np.asarray(array)
    finally:
        close_lazy_readers(path)

    assert np.array_equal(got, data)


def test_a_pyramid_gives_none_as_before(tmp_path):
    """解像度の階層を持つ系列は、以前と同じく ``None`` (実体で読む経路へ)。

    以前の zarr 経由の読み方では、階層があると zarr の配列ではなくグループに
    なり、読めずに ``None`` を返していた。階層の扱いを変えるなら別の変更にする。
    """
    data = np.zeros((2, 128, 128), np.uint16)
    path = tmp_path / "pyramid.ome.tif"
    with tifffile.TiffWriter(str(path), ome=True) as tif:
        tif.write(data, subifds=1, metadata={"axes": "ZYX"}, tile=(64, 64))
        tif.write(data[:, ::2, ::2], subfiletype=1, tile=(64, 64))

    assert read_lazy_tczyx(path) is None
    assert open_lazy_reader_count(path) == 0
