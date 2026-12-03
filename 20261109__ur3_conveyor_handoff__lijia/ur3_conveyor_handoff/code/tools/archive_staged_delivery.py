"""Create and fully verify one self-contained tar.zst archive from a staged manifest."""
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import threading


def create_verified_archive(OUT,PAYLOAD,ARCHIVE,expected,total,progress):
    temporary=ARCHIVE.with_suffix(ARCHIVE.suffix+'.partial');assert not temporary.exists()
    zstd='/data1/llj/anaconda3/bin/zstd';progress('compressing_archive',payload_bytes=total)
    compressed_hash=hashlib.sha256();written=0;reported=0
    with temporary.open('wb') as output,(OUT/'archive_tar.log').open('wb') as errors:
        tar=subprocess.Popen(['tar','--hard-dereference','--sort=name','--format=pax','--numeric-owner','--owner=0','--group=0',
            '-C',str(OUT),'-cf','-',PAYLOAD.name],stdout=subprocess.PIPE,stderr=errors)
        compressor=subprocess.Popen([zstd,'-q','-T1','-1','-c'],stdin=tar.stdout,stdout=subprocess.PIPE,stderr=errors)
        tar.stdout.close()
        for block in iter(lambda:compressor.stdout.read(4*1024**2),b''):
            output.write(block);compressed_hash.update(block);written+=len(block)
            if written-reported>=512*1024**2:
                output.flush();os.fdatasync(output.fileno());os.posix_fadvise(output.fileno(),reported,written-reported,os.POSIX_FADV_DONTNEED)
                reported=written;progress('compressing_archive',compressed_bytes_written=written,payload_bytes=total)
        compressor.stdout.close();assert compressor.wait()==0 and tar.wait()==0
        output.flush();os.fsync(output.fileno())
    temporary.replace(ARCHIVE);archive_sha=compressed_hash.hexdigest()
    progress('verifying_archive',archive_bytes=written)
    decoder=subprocess.Popen([zstd,'-q','-d','-c'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    read_hash=hashlib.sha256();feed_errors=[]
    def feed():
        try:
            with ARCHIVE.open('rb') as stream:
                for block in iter(lambda:stream.read(4*1024**2),b''):
                    read_hash.update(block);decoder.stdin.write(block)
            decoder.stdin.close()
        except BaseException as error:feed_errors.append(repr(error))
    feeder=threading.Thread(target=feed,daemon=True);feeder.start();seen=set();verified_bytes=0
    try:
        with tarfile.open(fileobj=decoder.stdout,mode='r|') as archive:
            for member in archive:
                if member.isdir():continue
                assert member.isfile() and not member.issym() and not member.islnk(),member.name
                prefix=PAYLOAD.name+'/';assert member.name.startswith(prefix)
                name=member.name[len(prefix):];assert name in expected and name not in seen and '..' not in Path(name).parts
                digest=hashlib.sha256();stream=archive.extractfile(member)
                for block in iter(lambda:stream.read(4*1024**2),b''):digest.update(block)
                assert digest.hexdigest()==expected[name],name
                seen.add(name);verified_bytes+=member.size
                if member.size>100*1024**2 or len(seen)%100==0:
                    progress('verifying_archive',files_done=len(seen),files_total=len(expected),verified_bytes=verified_bytes)
        # Consume the tar record padding so the producer can finish and its hash covers the entire archive.
        while decoder.stdout.read(1024**2):pass
        feeder.join(timeout=60);assert not feeder.is_alive() and not feed_errors,feed_errors
        assert decoder.wait(timeout=60)==0 and seen==set(expected)
        assert read_hash.hexdigest()==archive_sha
    finally:
        if decoder.poll() is None:decoder.terminate();decoder.wait(timeout=10)
        decoder.stdout.close()
    (OUT/(ARCHIVE.name+'.sha256')).write_text(archive_sha+'  '+ARCHIVE.name+'\n')
    return dict(archive=str(ARCHIVE),archive_bytes=written,archive_sha256=archive_sha,verified_payload_files=len(seen),verified_payload_bytes=verified_bytes)
