"""Defect snapshots. S3 in production, a local folder otherwise. Both return a URI that is saved with the
defect record, and resolve() turns that URI back into something the API can serve."""

from pathlib import Path


class LocalBlobStore:
    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return f"local://{key}"

    def resolve(self, uri: str) -> Path | str:
        return self._path(uri.removeprefix("local://"))

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError(f"key escapes the artifact folder: {key}")
        return path


class S3BlobStore:
    def __init__(self, bucket: str, region: str):
        import boto3

        self.bucket = bucket
        self._s3 = boto3.client("s3", region_name=region)

    def put(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return f"s3://{self.bucket}/{key}"

    def resolve(self, uri: str) -> Path | str:
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        return self._s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=900)


def make_blob_store(settings):
    if settings.s3_bucket:
        return S3BlobStore(settings.s3_bucket, settings.aws_region)
    return LocalBlobStore(settings.local_artifact_dir)
