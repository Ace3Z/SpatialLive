using UnityEngine;

namespace SpatialLive.Capture
{
    // A furnished room made of primitives, standing in for passthrough when the Quest is simulated in the editor.
    // Built around the starting head pose: eye height 1.6 m, furniture ahead of the user.
    public static class SimulatedRoom
    {
        public const string RootName = "Simulated Room";
        const float EyeHeight = 1.6f, Width = 5f, Depth = 6f, Height = 2.7f, Behind = 1.5f;

        static Shader litShader;

        public static GameObject Build(Transform head)
        {
            var existing = GameObject.Find(RootName);
            if (existing != null) return existing;
            litShader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");

            Vector3 forward = Vector3.ProjectOnPlane(head != null ? head.forward : Vector3.forward, Vector3.up);
            if (forward.sqrMagnitude < 1e-4f) forward = Vector3.forward;
            var root = new GameObject(RootName).transform;
            root.SetPositionAndRotation(
                new Vector3(head != null ? head.position.x : 0, (head != null ? head.position.y : EyeHeight) - EyeHeight,
                    head != null ? head.position.z : 0),
                Quaternion.LookRotation(forward.normalized, Vector3.up));

            // Room shell. Local +z is ahead of the user, who stands Behind metres from the back wall.
            float zMid = Depth / 2 - Behind;
            Color wall = new Color(.86f, .84f, .80f), accent = new Color(.42f, .55f, .62f);
            Box(root, "Floor", new Vector3(0, -.05f, zMid), new Vector3(Width, .1f, Depth), new Color(.55f, .40f, .27f));
            Box(root, "Ceiling", new Vector3(0, Height + .05f, zMid), new Vector3(Width, .1f, Depth), new Color(.95f, .95f, .94f));
            Box(root, "Front wall", new Vector3(0, Height / 2, Depth - Behind), new Vector3(Width, Height, .1f), accent);
            Box(root, "Back wall", new Vector3(0, Height / 2, -Behind), new Vector3(Width, Height, .1f), wall);
            Box(root, "Left wall", new Vector3(-Width / 2, Height / 2, zMid), new Vector3(.1f, Height, Depth), wall);
            Box(root, "Right wall", new Vector3(Width / 2, Height / 2, zMid), new Vector3(.1f, Height, Depth), wall);
            var window = Box(root, "Window", new Vector3(-Width / 2 + .06f, 1.5f, 2f), new Vector3(.02f, 1.2f, 1.6f), new Color(.75f, .88f, 1f));
            Emissive(window, new Color(.6f, .75f, .9f));
            Box(root, "Rug", new Vector3(0, .005f, 2.2f), new Vector3(2.2f, .01f, 1.6f), new Color(.72f, .62f, .45f));

            Chair(root, new Vector3(-.7f, 0, 1.9f), 20f, new Color(.75f, .25f, .2f));
            // A second chair, so a name finds several and the room has one closer to the door.
            Chair(root, new Vector3(.35f, 0, 3.1f), -35f, new Color(.25f, .45f, .55f));
            Box(root, "Door", new Vector3(Width / 2 - .06f, 1.02f, 3.3f), new Vector3(.04f, 2.04f, .9f), new Color(.62f, .5f, .38f));
            Box(root, "Door handle", new Vector3(Width / 2 - .1f, 1.0f, 2.95f), new Vector3(.04f, .03f, .14f), new Color(.8f, .8f, .78f));
            Table(root, new Vector3(.9f, 0, 2.4f), new Color(.45f, .3f, .18f));
            Sofa(root, new Vector3(0, 0, Depth - Behind - .5f), new Color(.3f, .36f, .45f));
            Lamp(root, new Vector3(1.8f, 0, Depth - Behind - .5f));
            Plant(root, new Vector3(-1.9f, 0, Depth - Behind - .5f));
            Box(root, "Shelf", new Vector3(Width / 2 - .2f, .9f, .9f), new Vector3(.35f, 1.8f, 1f), new Color(.92f, .92f, .9f));
            for (int i = 0; i < 3; i++)
                Box(root, "Books " + i, new Vector3(Width / 2 - .25f, .45f + i * .55f, .9f), new Vector3(.25f, .3f, .7f),
                    Color.HSVToRGB(.08f + i * .3f, .5f, .7f));

            var light = new GameObject("Room light", typeof(Light)).GetComponent<Light>();
            light.transform.SetParent(root, false);
            light.type = LightType.Directional;
            light.intensity = 1.1f;
            light.shadows = LightShadows.Soft;
            light.transform.localRotation = Quaternion.Euler(55, 30, 0);
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(.55f, .55f, .58f);
            return root.gameObject;
        }

        static void Chair(Transform root, Vector3 at, float yaw, Color color)
        {
            var chair = Group(root, "Chair", at, yaw);
            Box(chair, "Seat", new Vector3(0, .45f, 0), new Vector3(.48f, .08f, .48f), color);
            Box(chair, "Back", new Vector3(0, .8f, -.22f), new Vector3(.48f, .62f, .06f), color);
            Legs(chair, .2f, .2f, .42f, new Color(.2f, .2f, .2f));
        }

        static void Table(Transform root, Vector3 at, Color color)
        {
            var table = Group(root, "Table", at, 0);
            Box(table, "Top", new Vector3(0, .74f, 0), new Vector3(1.2f, .05f, .7f), color);
            Legs(table, .55f, .3f, .72f, color);
            Box(table, "Mug", new Vector3(.25f, .81f, .1f), new Vector3(.08f, .1f, .08f), Color.white);
            Box(table, "Laptop", new Vector3(-.2f, .775f, 0), new Vector3(.34f, .02f, .24f), new Color(.6f, .6f, .62f));
        }

        static void Sofa(Transform root, Vector3 at, Color color)
        {
            var sofa = Group(root, "Sofa", at, 180);
            Box(sofa, "Base", new Vector3(0, .22f, 0), new Vector3(2f, .44f, .9f), color);
            Box(sofa, "Back", new Vector3(0, .6f, .35f), new Vector3(2f, .5f, .2f), color);
            Box(sofa, "Arm L", new Vector3(-.95f, .55f, 0), new Vector3(.15f, .3f, .9f), color);
            Box(sofa, "Arm R", new Vector3(.95f, .55f, 0), new Vector3(.15f, .3f, .9f), color);
            Box(sofa, "Cushion", new Vector3(-.5f, .55f, .15f), new Vector3(.4f, .35f, .12f), new Color(.9f, .75f, .3f));
        }

        static void Lamp(Transform root, Vector3 at)
        {
            var lamp = Group(root, "Floor lamp", at, 0);
            Shape(lamp, PrimitiveType.Cylinder, "Base", new Vector3(0, .02f, 0), new Vector3(.3f, .02f, .3f), new Color(.15f, .15f, .15f));
            Shape(lamp, PrimitiveType.Cylinder, "Pole", new Vector3(0, .8f, 0), new Vector3(.03f, .8f, .03f), new Color(.15f, .15f, .15f));
            var shade = Shape(lamp, PrimitiveType.Cylinder, "Shade", new Vector3(0, 1.6f, 0), new Vector3(.4f, .15f, .4f), new Color(1f, .95f, .8f));
            Emissive(shade, new Color(.8f, .7f, .45f));
        }

        static void Plant(Transform root, Vector3 at)
        {
            var plant = Group(root, "Plant", at, 0);
            Shape(plant, PrimitiveType.Cylinder, "Pot", new Vector3(0, .18f, 0), new Vector3(.35f, .18f, .35f), new Color(.7f, .4f, .3f));
            Shape(plant, PrimitiveType.Sphere, "Leaves", new Vector3(0, .7f, 0), new Vector3(.65f, .8f, .65f), new Color(.25f, .5f, .25f));
        }

        static void Legs(Transform parent, float x, float z, float height, Color color)
        {
            for (int i = 0; i < 4; i++)
                Box(parent, "Leg " + i, new Vector3(i % 2 == 0 ? -x : x, height / 2, i < 2 ? -z : z),
                    new Vector3(.04f, height, .04f), color);
        }

        static Transform Group(Transform root, string name, Vector3 at, float yaw)
        {
            var group = new GameObject(name).transform;
            group.SetParent(root, false);
            group.localPosition = at;
            group.localRotation = Quaternion.Euler(0, yaw, 0);
            return group;
        }

        static GameObject Box(Transform parent, string name, Vector3 at, Vector3 size, Color color) =>
            Shape(parent, PrimitiveType.Cube, name, at, size, color);

        static GameObject Shape(Transform parent, PrimitiveType type, string name, Vector3 at, Vector3 size, Color color)
        {
            var shape = GameObject.CreatePrimitive(type);
            shape.name = name;
            shape.transform.SetParent(parent, false);
            shape.transform.localPosition = at;
            shape.transform.localScale = size;
            var material = new Material(litShader);
            material.SetColor("_BaseColor", color);
            material.color = color;
            material.SetFloat("_Smoothness", .2f);
            shape.GetComponent<Renderer>().sharedMaterial = material;
            return shape;
        }

        static void Emissive(GameObject shape, Color emission)
        {
            var material = shape.GetComponent<Renderer>().sharedMaterial;
            material.EnableKeyword("_EMISSION");
            material.SetColor("_EmissionColor", emission);
        }
    }
}
