using UnityEngine;
using UnityEngine.Rendering;

namespace SpatialLive.Positioning
{
    // The selected instance drawn where it stands: a translucent skin over the depth the mask
    // covered, and the upright box fitted to it. Built in world space at the capture, then it
    // follows the card's spatial anchor through tracking corrections.
    public sealed class InstanceOverlay : MonoBehaviour
    {
        const float SkinAlpha = 0.35f, EdgeWidth = 0.006f;
        static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        Mesh mesh;
        Material skinMaterial, edgeMaterial;
        Transform anchor;
        Pose anchoredPose;

        public static InstanceOverlay Create(ObjectSurface surface, YawBox? box, Color colour)
        {
            var overlay = new GameObject("Instance Overlay").AddComponent<InstanceOverlay>();
            overlay.Build(surface, box, colour);
            return overlay;
        }

        void Build(ObjectSurface surface, YawBox? box, Color colour)
        {
            if (surface.Triangles.Count > 0)
            {
                mesh = new Mesh { name = "Instance Skin" };
                if (surface.Points.Count > 65535) mesh.indexFormat = IndexFormat.UInt32;
                mesh.SetVertices(surface.Points);
                mesh.SetTriangles(surface.Triangles, 0);
                mesh.RecalculateBounds();
                var skin = new GameObject("Skin", typeof(MeshFilter), typeof(MeshRenderer));
                skin.transform.SetParent(transform, false);
                skin.GetComponent<MeshFilter>().sharedMesh = mesh;
                // Shipped from Resources so the build keeps URP Unlit's transparent variant.
                skinMaterial = Tinted("InstanceOverlay", new Color(colour.r, colour.g, colour.b, SkinAlpha));
                var renderer = skin.GetComponent<MeshRenderer>();
                renderer.sharedMaterial = skinMaterial;
                renderer.shadowCastingMode = ShadowCastingMode.Off;
            }
            if (!box.HasValue) return;
            edgeMaterial = Tinted("PanelMarker", colour);
            var edges = YawBox.Edges;
            for (int i = 0; i < edges.Length; i += 2)
            {
                var line = new GameObject("Box Edge").AddComponent<LineRenderer>();
                line.transform.SetParent(transform, false);
                line.sharedMaterial = edgeMaterial;
                line.useWorldSpace = false;
                line.positionCount = 2;
                line.widthMultiplier = EdgeWidth;
                line.shadowCastingMode = ShadowCastingMode.Off;
                line.SetPosition(0, box.Value.Corner(edges[i]));
                line.SetPosition(1, box.Value.Corner(edges[i + 1]));
            }
        }

        static Material Tinted(string resource, Color colour)
        {
            var source = Resources.Load<Material>(resource);
            if (source == null) { Debug.LogWarning($"SpatialLive positioning: material {resource} is missing."); return null; }
            var material = new Material(source);
            material.SetColor(BaseColorId, colour);
            return material;
        }

        // Live tracking redraws the skin many times a second: swap the mesh's data and keep the
        // objects and material. False when this overlay was built without a skin.
        public bool TryReplaceSkin(ObjectSurface surface)
        {
            if (mesh == null) return false;
            mesh.Clear();
            mesh.indexFormat = surface.Points.Count > 65535 ? IndexFormat.UInt32 : IndexFormat.UInt16;
            mesh.SetVertices(surface.Points);
            mesh.SetTriangles(surface.Triangles, 0);
            mesh.RecalculateBounds();
            return true;
        }

        // From now on the overlay moves with the anchor when tracking corrects it.
        public void AttachTo(Transform spatialAnchor)
        {
            anchor = spatialAnchor;
            var inverse = Quaternion.Inverse(anchor.rotation);
            anchoredPose = new Pose(inverse * (transform.position - anchor.position), inverse * transform.rotation);
        }

        void LateUpdate()
        {
            if (anchor == null) return;
            transform.SetPositionAndRotation(anchor.TransformPoint(anchoredPose.position), anchor.rotation * anchoredPose.rotation);
        }

        void OnDestroy()
        {
            if (mesh != null) Destroy(mesh);
            if (skinMaterial != null) Destroy(skinMaterial);
            if (edgeMaterial != null) Destroy(edgeMaterial);
        }
    }
}
