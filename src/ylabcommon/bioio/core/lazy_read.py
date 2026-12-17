"""TIFF を **遅延 (dask) 配列** として正準レイアウト ``TCZYX`` で読む。

slice-analysis の ``models/stack_image.read_lazy_tczyx`` が元。**名前も返す形も
そちらに合わせてある** —— slice-analysis がそのまま import に差し替えられるように。
踏んだ問題と実測はこちらに写した。

いつ遅延が得か (**測ってから使うこと**)
--------------------------------------
遅延は「速い読み方」ではない。**大きいものの一部だけ読むとき**に効く仕掛けで、
小さいものを丸ごと読むときは余計な段取りのぶん損をする。この環境での実測
(遅延の側は、以前の zarr 経由の読み方で測ったもの。いまの読み方は下の
「読み出しの並列」):

    A) Keyence の生タイル 360x480 を **丸ごと** 読む
        BioImage dask         11.8 ms
        tifffile zarr         25.1 ms   <- 遅延のほうが 2 倍遅い
        tifffile 直読み        2.0 ms   <- 一番速い

    B) マージ後くらいの塊 (C=2, Z=40, 1024x1024, 160 MB) の **1 面だけ** 読む
        tifffile zarr          6.4 ms
        tifffile 直読み       50.6 ms   <- 8 倍遅い
       同じ 1 面のピーク RAM
        tifffile zarr          2.1 MB
        tifffile 直読み      160.0 MB   <- 76 倍

つまり **この関数はマージ後の切片 (B) 用**である。生タイルを全部読む経路 (A) に
持ち込むと遅くなる —— タイルは必ず丸ごと使うので、遅延にする意味が無い。

slice-analysis の ``read_lazy_tczyx`` は同じ選択を、大きい OME-TIFF (1024x1024)
での実測 —— BioImage dask 144.6 / tifffile zarr 28.0 / page 直読み 17.5 ms/面 ——
から取っている。**そちらと A の順位が逆なのは矛盾ではない**: 測っている物が
「大きい塊の 1 面」と「小さいファイル 1 つ丸ごと」で違う。

読み出しの並列
--------------
以前は ``da.from_zarr(series.aszarr())`` で読んでいた。zarr 3 は tifffile のストアの
読み出しと復号をイベントループのスレッド 1 本で行うので、dask のスレッド数に関係なく
**復号が 1 コア**だった (``aszarr(maxworkers=...)`` を増やしても変わらなかった)。
いまは TIFF のセグメント (strip か tile) 1 つを dask のタスク 1 つにし、錠の中では
バイト列を読むだけ、復号は dask の各スレッドが行う (:func:`_segment_array`)。
チャンクの切れ目は以前と同じなので、値も、この配列から先の計算で足し合わせる順も
変わらない。

slice-analysis の書き出し (``BioIOWriter``、zlib level 9、128 行の strip) で書いた
合成データ T30 x C2 x Z40 x 1024x1024 uint16 (2.15 GB) を、4 コアのコンテナで
ページキャッシュに載せてから読んだ実測 (2026-12-17):

    1 面                         0.039 s -> 0.010 s
    3 フレーム (240 面)           5.06 s  -> 1.78 s
    3 フレームの 400x400 の範囲    2.49 s  -> 0.79 s
    参考: tifffile 直読み 240 面 (maxworkers=4)  0.42 s

残りの大半は dask がタスク 1 つごとに行う段取り (この画像では 1 面 8 タスク)。
チャンクを大きくすれば減るが、足し合わせの順が変わって float の平均が最下位桁で
変わりうるので、しない。

開いたままのファイル
--------------------
遅延配列は「読むときに開く」のではなく、**開いたハンドルを掴んだまま**必要な面
だけ読む。読み終わりが分からないので閉じ時を決められない。そこで開いたものを
控えておき、**上書きする直前に呼び出し側が閉じられるようにする**
(:func:`close_lazy_readers`)。

要る理由 (slice-analysis が実機で踏んだ): Windows は**開かれているファイルを
置き換えられない**。上書き保存が ``os.replace`` で ``PermissionError
[WinError 5]`` になり、本体は前回のまま残る。POSIX は開いたファイルへの rename
を許すので、Linux では再現しない。
"""
from __future__ import annotations

import os
from typing import Any

from ylabcommon.bioio.core.dim_order import to_tczyx

#: 開いたまま持っている ``TiffFile``。**パス -> ハンドルの一覧**。
_OPEN_LAZY_READERS: dict[str, list[Any]] = {}


def _reader_key(path: str | os.PathLike) -> str:
    """パスの表記ゆれを吸収した鍵。Windows は大文字小文字を区別しない。"""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def close_lazy_readers(path: str | os.PathLike) -> int:
    """``path`` に対して開いてある遅延読み出しを閉じる。閉じた数を返す。

    **これを呼んだあと、その配列からは読めなくなる。** 呼ぶのは「そのファイルを
    これから上書きする」ときだけにすること —— 上書きするなら、古い画素を指した
    配列はどのみち用済みである。
    """
    handles = _OPEN_LAZY_READERS.pop(_reader_key(path), [])
    closed = 0
    for tif in handles:
        try:
            tif.close()
            closed += 1
        except Exception:
            # 閉じられなくても先へ進む。ここで止めると、閉じるための処理が
            # 保存そのものを妨げることになる。
            pass
    return closed


def open_lazy_readers(path: str | os.PathLike) -> list[Any]:
    """``path`` に対して開いたままの ``TiffFile`` の写し。

    **閉じたことを確かめたい側のために公開している。** 記述子の数
    (:func:`open_lazy_reader_count` や ``/proc/self/fd``) では足りない場面が
    ある —— ファイルを置き換えたあとは、古い inode を指したままの記述子が
    新しい宛先と一致しないので、**閉じていなくても 0 に見える**。
    「この ``TiffFile`` が閉じたか」を見るにはハンドルそのものが要る。

    返すのは帳簿の写しなので、これを触っても帳簿は変わらない。閉じるのは
    :func:`close_lazy_readers` の仕事。
    """
    return list(_OPEN_LAZY_READERS.get(_reader_key(path), []))


def open_lazy_reader_count(path: str | os.PathLike) -> int:
    """``path`` に対して開いたままの数。後片付けを確かめるためのもの。"""
    return len(_OPEN_LAZY_READERS.get(_reader_key(path), []))


def _segment_array(tif: Any, series: Any) -> Any:
    """``series`` の画素を、**TIFF のセグメント (strip か tile) 1 つ = 1 チャンク**の
    遅延配列にする。軸は ``series.axes`` のまま (並べ替えは :func:`to_tczyx`)。

    どのページのどのセグメントを、どのファイルの何バイト目から読むかは tifffile の
    zarr ストア (``tifffile.zarr.ZarrTiffStore`` の ``_parse_key`` と ``get``) と同じ。
    チャンクの切れ目もストアと同じ (1 セグメント = 1 チャンク) なので、この配列から
    先の計算 (dask のチャンクごとの和や平均) は以前と同じ順で足し合わされる。違うのは:

    * **復号を錠の外で行う。** 錠を持つのはページを引いてバイト列を読む間だけ。
      復号 (``TiffPage.decode``) は dask のスレッドがそれぞれ行うので、圧縮された
      画像は全コアで解ける (モジュールの説明の「読み出しの並列」)
    * 端のセグメントは短いまま 1 チャンクにする。ストアは端も全体の大きさに
      埋めて復号し (``_fullsize``)、配列の外を zarr が切り落としていた

    Raises:
        ValueError: ページが 1 画素 1 標本 (グレースケール) の ``YX`` でないもの
            (RGB の ``S`` 軸は :func:`to_tczyx` も断る)。解像度の階層 (pyramid) を
            持つ系列。以前の zarr 経由の読み方は、階層があると配列ではなく
            グループになって読めず ``None`` を返していた。同じものを同じく断る。
    """
    import math
    import uuid

    import dask.array as da
    import numpy as np
    import tifffile

    keyframe = series.keyframe
    shape = tuple(int(n) for n in series.shape)
    page_shape = tuple(int(n) for n in keyframe.shape)
    if (keyframe.samplesperpixel != 1 or keyframe.imagedepth != 1
            or len(page_shape) != 2 or len(keyframe.chunks) != 2
            or not series.axes.endswith("YX") or shape[-2:] != page_shape):
        raise ValueError(
            "Only grayscale YX pages are read lazily; got axes %r, page shape %s, "
            "%d samples per pixel, image depth %d."
            % (series.axes, page_shape, keyframe.samplesperpixel, keyframe.imagedepth))
    if len(series.levels) > 1:
        raise ValueError(
            "Pyramid series (%d levels) are not read lazily." % len(series.levels))

    frames = shape[:-2]
    height, width = page_shape
    # strip なら (rowsperstrip, 幅)、tile なら (tile の高さ, 幅)。1 枚に収まる tile は詰める
    seg_h, seg_w = (min(int(n), size) for n, size in zip(keyframe.chunks, page_shape))
    segments_per_row = math.ceil(width / seg_w)      # strip は 1
    rows = tuple(min(seg_h, height - y) for y in range(0, height, seg_h))
    cols = tuple(min(seg_w, width - x) for x in range(0, width, seg_w))
    chunks = tuple((1,) * n for n in frames) + (rows, cols)
    dtype = np.dtype(series.dtype).newbyteorder("=")
    nodata = keyframe.nodata
    contiguous = series.dataoffset is not None

    # 錠は tifffile のストアと同じく、根のファイルの錠を全ファイルに使う。FileCache は
    # 閉じているファイル (複数ファイルの OME で tifffile が開き終えて閉じた兄弟) を
    # 開き直して読む。
    fh = tif.filehandle
    fh.set_lock(True)
    filecache = tifffile.FileCache(lock=fh.lock)

    def _locate(pageindex: int, index: int) -> tuple[Any, int, int]:
        """``(ページ, 位置, バイト数)``。位置かバイト数が 0 なら空のセグメント。"""
        if contiguous:
            # 画素が続けて並ぶ (または IFD が先頭の 1 つしかない) 系列。2 枚目以降の
            # ページは 1 枚目のセグメントの位置から、ページの大きさずつずらして読む
            page = series[0]
            if page is None or page.dtype is None or page.keyframe is None:
                return None, 0, 0
            offset = pageindex * page.size * page.dtype.itemsize + page.dataoffsets[index]
            return page, offset, page.databytecounts[index]
        page = series[pageindex]
        if page is None or page.keyframe is None:
            return None, 0, 0
        return page, page.dataoffsets[index], page.databytecounts[index]

    def _load(block_id: tuple[int, ...] | None = None) -> Any:
        assert block_id is not None
        *frame_index, iy, ix = block_id
        pageindex = int(np.ravel_multi_index(frame_index, frames)) if frames else 0
        index = iy * segments_per_row + ix
        h, w = rows[iy], cols[ix]
        with filecache.lock:
            page, offset, bytecount = _locate(pageindex, index)
            data = None
            if offset and bytecount:
                data = filecache.read(page.parent.filehandle, offset, bytecount)
                # 復号器はページの形ごとに tifffile が作って控える。控えへの出し入れは
                # 錠の中で済ませ、復号そのものは錠の外で行う
                decode = page.keyframe.decode
                kwargs = {}
                if page.jpegtables is not None:
                    kwargs["jpegtables"] = page.jpegtables
                if page.keyframe.jpegheader is not None:
                    kwargs["jpegheader"] = page.keyframe.jpegheader
        if data is None:
            segment = np.full((h, w), nodata, dtype)
        else:
            decoded = decode(data, index, **kwargs)[0]          # (1, 長さ, 幅, 1)
            segment = decoded[0, :h, :w, 0]
            if segment.shape != (h, w):
                raise ValueError(
                    "TIFF segment %d of page %d decodes to %s, expected (%d, %d)."
                    % (index, pageindex, tuple(decoded.shape), h, w))
        return segment.astype(dtype, copy=False).reshape((1,) * len(frames) + (h, w))

    # 名前は開くたびに変える。同じ名前の配列が 2 つあると、dask は片方のハンドルで
    # 両方を読む (閉じた方を掴むと読めない)。
    return da.map_blocks(_load, dtype=dtype, chunks=chunks,
                         meta=np.empty((0,) * len(shape), dtype=dtype),
                         name="read-tiff-" + uuid.uuid4().hex)


def read_lazy_tczyx(path: str | os.PathLike) -> Any:
    """TIFF を遅延配列として ``TCZYX`` で返す。遅延で読めなければ ``None``。

    ``None`` になるのは、TIFF でない・開けない・軸が ``TCZYX`` 以外を含む・ページが
    グレースケールの ``YX`` でない場合。
    呼び出し側は実体で読む従来の経路へ落とす。**理由を知りたいときは実体で
    読んでから** :func:`to_tczyx` **を呼ぶこと** —— そちらは黙って ``None`` に
    せず、どの軸が駄目かを言って落ちる。

    tifffile は**大きさ 1 の軸を落とす** (Z=1 で保存した OME-TIFF は ``TCYX``
    になる、slice-analysis 実測)。落ちた軸は :func:`to_tczyx` が戻す。

    チャンクは TIFF のセグメント (strip か tile) 1 つで、復号は dask の各スレッドが
    行う (:func:`_segment_array`)。
    """
    import tifffile

    # **TiffFile を控える。** ``tifffile.TiffFile(path).series[0]`` と書くと
    # 開いたハンドルはどこからも掴めず、閉じる手が無くなる。
    try:
        tif = tifffile.TiffFile(os.fspath(path))
    except Exception:
        return None

    try:
        series = tif.series[0]
        array = to_tczyx(_segment_array(tif, series), series.axes)
    except Exception:
        # 配列を返さないのにハンドルだけ残ると、そのファイルは以降どこからも
        # 上書きできなくなる。**ここで閉じる。**
        tif.close()
        return None

    _OPEN_LAZY_READERS.setdefault(_reader_key(path), []).append(tif)
    return array
