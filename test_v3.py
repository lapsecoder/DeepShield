import io
import unittest
from datetime import datetime, timedelta, timezone

import c2pa
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from PIL import Image

from evidence import credentials, limitations, summarize_manifest, workflow_hint


def signed_image():
    """Ephemeral local test CA and signer. No timestamp or network service."""
    now = datetime.now(timezone.utc)
    ca = ec.generate_private_key(ec.SECP256R1())
    leaf = ec.generate_private_key(ec.SECP256R1())

    def name(value):
        return x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, value)])

    def certificate(key, root):
        builder = (
            x509.CertificateBuilder()
            .issuer_name(name("Test CA"))
            .subject_name(name("Test CA" if root else "Test signer"))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(hours=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(root, None), True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(ca.public_key()),
                False,
            )
            .add_extension(
                x509.KeyUsage(
                    True, False, False, False, False, root, root, False, False
                ),
                True,
            )
        )
        if not root:
            builder = builder.add_extension(
                x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.EMAIL_PROTECTION]),
                False,
            )
        return builder.sign(ca, hashes.SHA256()).public_bytes(
            serialization.Encoding.PEM
        )

    chain = certificate(leaf, False) + certificate(ca, True)
    key = leaf.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    info = c2pa.C2paSignerInfo(c2pa.C2paSigningAlg.ES256, chain, key, None)
    original, output = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (64, 64)).save(original, "JPEG")
    original.seek(0)
    action = {
        "action": "c2pa.created",
        "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    }
    manifest = {
        "title": "Test",
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [action]}}],
    }
    with c2pa.Signer.from_info(info) as signer, c2pa.Builder(manifest) as builder:
        builder.sign(signer, "image/jpeg", original, output)
    return output.getvalue()


class EvidenceTests(unittest.TestCase):
    def test_signed_and_changed(self):
        raw = signed_image()
        result = credentials(raw, "JPEG")
        self.assertEqual(result, {"status": "valid", "claims": ["AI generation"]})
        changed = bytearray(raw)
        changed[-5] ^= 1
        self.assertEqual(credentials(changed, "JPEG"), {"status": "invalid"})

    def test_unsigned(self):
        for fmt in ("JPEG", "PNG", "WEBP"):
            data = io.BytesIO()
            Image.new("RGB", (300, 300)).save(data, fmt)
            self.assertEqual(credentials(data.getvalue(), fmt), {"status": "absent"})

    def test_no_claims_on_failure(self):
        self.assertEqual(
            summarize_manifest("Invalid", {"assertions": [None]}), {"status": "invalid"}
        )

    def test_workflow_hint_is_bounded(self):
        image = Image.new("RGB", (10, 10))
        image.format = "PNG"
        for prompt in ("private", "{}", "[" * 5000, "x" * 70000):
            image.info["prompt"] = prompt
            self.assertIsNone(workflow_hint(image))
        image.info["prompt"] = (
            '{"1":{"class_type":"KSampler","inputs":{"text":"private"}}}'
        )
        self.assertEqual(workflow_hint(image), "ComfyUI sampler workflow")
        image.info["parameters"] = "private Steps: 22, Sampler: Euler, Seed: 1"
        self.assertEqual(workflow_hint(image), "diffusion sampler settings")

    def test_extreme_aspect(self):
        from app import maps

        result = maps(Image.new("RGB", (1, 3000)), None)
        self.assertEqual(set(result), {"Frequency", "Compression"})

    def test_limitations(self):
        self.assertEqual(limitations(Image.new("RGB", (512, 512))), [])
        self.assertEqual(len(limitations(Image.new("RGBA", (600, 64)))), 2)
        data = io.BytesIO()
        Image.new("RGB", (512, 512)).save(data, "JPEG", quality=35)
        with Image.open(data) as src:
            self.assertIn("compression", limitations(src)[0])
