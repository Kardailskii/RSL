# -*- coding: utf-8 -*-
"""Достать один файл из удалённого zip-архива без скачивания всего архива.

Использует HTTP Range-запросы: читает хвост архива (EOCD), центральный каталог,
находит нужный файл и качает только его сжатые байты. Поддерживает ZIP64.

Запуск:
    python tools/extract_zip_member.py <url> annotations.csv data/annotations.csv
"""
import sys
import struct
import zlib
import requests

UA = {"User-Agent": "curl/8"}


def http_size(url):
    r = requests.head(url, headers=UA, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def http_range(url, start, end):
    """Байты [start, end) — end не включается."""
    r = requests.get(url, headers={**UA, "Range": f"bytes={start}-{end - 1}"}, stream=True)
    r.raise_for_status()
    return r.content


def find_eocd(url, size):
    """Найти конец центрального каталога (EOCD), с поддержкой ZIP64."""
    tail_len = min(size, 128 * 1024)
    tail = http_range(url, size - tail_len, size)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("EOCD не найден")
    (sig, disk, cd_disk, entries_disk, entries_total, cd_size, cd_offset,
     comment_len) = struct.unpack_from("<IHHHHIIH", tail, pos)

    # ZIP64: значения 0xFFFF/0xFFFFFFFF означают «смотри в ZIP64-записях»
    if entries_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07")
        if loc_pos < 0:
            raise RuntimeError("ZIP64 locator не найден")
        (lsig, ld, loff, ltotal) = struct.unpack_from("<IIQI", tail, loc_pos)
        rec = http_range(url, loff, loff + 56)
        (rsig, rsize, ver_made, ver_need, rdisk, rcd_disk, rentries_disk,
         rentries_total, rcd_size, rcd_offset) = struct.unpack_from("<IQHHIIQQQQ", rec, 0)
        cd_size, cd_offset, entries_total = rcd_size, rcd_offset, rentries_total

    return cd_offset, cd_size, entries_total


def zip64_extra(extra, need_size, need_offset):
    """Разобрать extra-поле ZIP64 (ID 0x0001) для размера/смещения."""
    size = offset = None
    i = 0
    while i + 4 <= len(extra):
        hid, hlen = struct.unpack_from("<HH", extra, i)
        body = extra[i + 4:i + 4 + hlen]
        if hid == 0x0001:
            j = 0
            if need_size and j + 8 <= len(body):
                size = struct.unpack_from("<Q", body, j)[0]
                j += 8
            if need_offset and j + 8 <= len(body):
                offset = struct.unpack_from("<Q", body, j)[0]
        i += 4 + hlen
    return size, offset


def find_member(url, member_name):
    size = http_size(url)
    cd_offset, cd_size, total = find_eocd(url, size)
    print(f"архив: {size/1e9:.2f} ГБ, файлов: {total}, центральный каталог: {cd_size/1e6:.1f} МБ")
    cd = http_range(url, cd_offset, cd_offset + cd_size)

    p = 0
    while p + 46 <= len(cd):
        if cd[p:p + 4] != b"PK\x01\x02":
            break
        (sig, ver_made, ver_need, flags, method, mtime, mdate, crc, csize,
         usize, nlen, elen, clen, disk_start, iattr, eattr, lho) = struct.unpack_from(
            "<IHHHHHHIIIHHHHHII", cd, p)
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if name.endswith(member_name):
            if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
                zsize, zoffset = zip64_extra(extra,
                                             csize == 0xFFFFFFFF,
                                             lho == 0xFFFFFFFF)
                csize = zsize if zsize is not None else csize
                lho = zoffset if zoffset is not None else lho
            print(f"найден: {name} (method={method}, csize={csize}, usize={usize})")
            return {"name": name, "method": method, "csize": csize,
                    "usize": usize, "lho": lho, "crc": crc}
        p += 46 + nlen + elen + clen
    raise RuntimeError(f"{member_name} не найден в архиве")


def extract(url, member_name, out_path):
    info = find_member(url, member_name)
    # локальный заголовок: 30 байт + имя + extra
    head = http_range(url, info["lho"], info["lho"] + 30)
    (lsig, ver, flags, method, mtime, mdate, crc, csize, usize, nlen, elen) = struct.unpack_from(
        "<IHHHHHIIIHH", head, 0)
    data_start = info["lho"] + 30 + nlen + elen
    raw = http_range(url, data_start, data_start + info["csize"])
    if info["method"] == 0:
        blob = raw
    elif info["method"] == 8:
        blob = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"метод сжатия {info['method']} не поддержан")
    if len(blob) != info["usize"]:
        print(f"[!] размер распакованного {len(blob)} != ожидаемого {info['usize']}")
    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"сохранено: {out_path} ({len(blob)/1e6:.2f} МБ)")


if __name__ == "__main__":
    url, member, out = sys.argv[1], sys.argv[2], sys.argv[3]
    extract(url, member, out)
