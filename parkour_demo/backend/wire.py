"""Versioned binary JPEG packets: small UTF-8 header, then untouched JPEG bytes."""
import json
import struct


def packet(header,frames,preview=b''):
    info={**header,'frame_lengths':[len(f)for f in frames],'preview_length':len(preview)}
    encoded=json.dumps(info,separators=(',',':')).encode()
    return b'PKV2'+struct.pack('!I',len(encoded))+encoded+b''.join(frames)+preview
