# Simulate clothing on an animated character

Start with **one fitted garment and a short movement**. The character's rig moves the body. NeDO uses the body as a collision surface, follows a few attachment points, and simulates the rest of the fabric. Once that works, add layers and bake the full shot.

You'll need Blender 4.2 or later, the [NeDO extension ZIP](https://github.com/Ni-zav/nedo-blender/releases), an animated body mesh, and a separate garment mesh. The steps use the v1.6.2 sidebar. No scripts or specific rig, pattern tool, or motion library are required.

## First bake at a glance

| Select | Set in the NeDO sidebar |
| --- | --- |
| Animated body mesh | **Collider** |
| Garment mesh | **Cloth** → choose a **Preset** → select a **Pin Group** |
| Same garment | **Advanced → Material & Elasticity → Pin Target** → body mesh, **Pin Mode → Hard Pin** |
| Scene | **Advanced → Collision & DAT** → enable **Self-Collision**, **Penetration-Free DAT** and **Joint Body DAT** |
| Short test | **Quality → Balanced**, **Bake → Shape Keys**, **Start 1**, **End 48** → **Bake Timeline** |

If you already have a fitted mesh and animation, [create the attachment group](#3-choose-what-follows-the-body). If the cloth misbehaves, [start with the first bad frame](#troubleshooting).

## 1. Prepare a short movement

1. In Blender, open **Edit → Preferences → Get Extensions**. Choose **Install from Disk** from the menu, select the extension ZIP and enable NeDO. In the 3D Viewport, press **N** and open **NeDO**.
2. Save a working copy of your scene. Play the character animation with the garments hidden. Check that the skin follows the bones cleanly, especially where limbs bend or touch. Fix any body deformation problems first.
3. Give the cloth time to settle. For a 24 fps shot, move the first action pose to frame **25**. In the Dope Sheet, shift the relevant keys together, including root motion. If the first keys are at frame 1, select all keys for the action, then press **G**, type **24**, and press Enter.
4. At frame **1**, pose the character to match the garment's initial fit. Keep limbs slightly apart. Key the pose controls and root transforms you changed. Scrub to frame 25 and check that the body eases into the action without a jump. For a static character, simply hold the fitting pose.

Use frames **1–24** for settling and **25–48** for the first movement test. If the toughest motion comes later, extend the test through it before committing to a long bake.

## 2. Fit a simple simulation mesh

At frame 1, inspect the fit from the front, side and back. Use **Alt+Z** for X-Ray when checking hidden areas.

- **Check scale.** With one Blender unit per metre, an adult character might be 1.75 units tall. Check **N → Item → Dimensions**. Apply scale to an unrigged garment with **Ctrl+A → Scale** before simulation. Avoid applying transforms to an animated rig mid-project.
- **Start with a single fabric surface.** Use connected quads or triangles with open garment edges. Keep render thickness, high-resolution subdivision and decorative geometry off the simulation mesh. Disable any Blender Cloth modifier on that copy.
- **If the garment already follows the skeleton**, duplicate it at the fitting pose. With thickness and smoothing disabled, use **Object → Convert → Mesh** on the copy to keep the evaluated fit. Clear any animated parent with **Alt+P → Clear Parent and Keep Transformation**. Check that the copy stays in place when you scrub before assigning NeDO. Keep the original as a backup, out of the simulation and render.
- **If starting from flat patterns**, arrange and join them into a wearable 3D surface first. Joining objects with **Ctrl+J** alone leaves the seam vertices disconnected. Weld matching seam pairs or deliberately connect them with loose sewing edges. NeDO treats loose edges as stitch springs, so remove stray edges. A fitted, welded mesh is the easiest first test.
- **Keep spacing even.** For an adult-scale test, try edges around 15–25 mm. Refine tight bends locally. Fix long narrow faces, duplicate surfaces and disconnected seams. If you remesh, recheck openings, material assignments, UVs and pin groups.
- **Leave room for contact.** Start with the fabric outside the body and each layer clear of its neighbour. Default body and self contact distances are 4 mm and 2 mm respectively at metre scale. Use these as starting guides, with extra room around moving joints. Check normals with **Face Orientation** and correct reversed faces.

Return to frame 1. In Object Mode, select the **body mesh** and click **Collider**. Leave its Armature modifier active. Select the garment and click **Cloth**, then choose the closest fabric **Preset**.

## 3. Choose what follows the body

Ask where the real garment would be supported. A narrow band might sit at the waist, a strap might attach at two points, and a draped panel might hang from one edge. Keep free edges and folds outside the group.

1. Select the garment, press **Tab** for Edit Mode, switch to vertex selection and deselect all with **Alt+A**. Select just the support vertices.
2. In **Object Data Properties → Vertex Groups**, click **+**, name the group `Support`, set **Weight** to **1.000** and click **Assign**. Deselect all and click **Select** in the group to verify its coverage.
3. Return to Object Mode. In **NeDO → Pin Group**, choose `Support`.
4. Open **Advanced → Material & Elasticity**. Set **Pin Target** to the animated **body mesh**. Choose **Hard Pin** for the first pass.

**Pin Group** chooses which garment vertices follow. **Pin Target** supplies the movement. With no mesh target, pins follow the garment object's transform. NeDO includes weights of 0.5 or higher. For a little give, choose **Soft Attach** and adjust **Attach Stiffness** instead of painting a weight gradient.

Check the fit near each attachment. NeDO normally binds to the nearest target surface at the start, so a hand resting against the waist can capture the wrong pins. Separate those surfaces in the fitting pose. If the target and garment have equal vertex counts, NeDO assumes corresponding vertex indices. Use a different-resolution body proxy if that correspondence is accidental.

## 4. Bake and inspect the test

1. Under **Advanced → Collision & DAT**, enable **Self-Collision** for folds and contact between garments. Enable **Penetration-Free DAT** and **Joint Body DAT**. Leave the other contact values at their defaults for now.
2. Choose **Quality → Balanced**. Set **Bake → Shape Keys**, **Start → 1** and **End → 48** in NeDO. Save the unbaked scene.
3. Click **Bake Timeline**. When it finishes, play the timeline and scrub the fastest movement from several angles. The support should follow the body while free edges lag, fold and settle. Look inside bends and around the back as well as through the camera.
4. To change the setup, use the **trash icon (Clear Bake)** beside Bake Timeline, return to frame 1, change one thing and bake again. Use **Reset** for a live preview. Clearing a bake removes its recorded motion, so save a copy first if you want to compare.

## 5. Add layers and tune the fabric

Add one garment at a time, working outward. Clear the test bake, return to the fitting pose and repeat steps 2–4 for the new piece. Give each piece its own preset and supports. Keep all interacting garments assigned **Cloth** and bake them together with **Self-Collision** enabled. The starting fit determines which layer sits outside.

With several objects solved together, NeDO uses point contacts against the body. Joint Body DAT's extra face and edge checks apply to individually solved cloth. Inspect tight spots even with DAT enabled.

Only tune what you can see. In **Advanced → Material & Elasticity**:

| Goal | Change |
| --- | --- |
| Match a known fabric weight | Choose the preset first. Divide GSM by 1,000 for **Density (kg/m²)**. For example, 180 GSM gives 0.180 kg/m². |
| Make folds softer or broader | Lower **Bending Stiffness** for softer folds. Raise it for broader, stiffer folds. |
| Reduce unwanted stretching | Increase **Stretch Stiffness** gradually. Check that the cut leaves room for movement. |
| Adjust sliding | **Body Friction** controls sliding against the character. **Self Friction** affects fabric contact. |

Fabric weight alone doesn't determine stiffness or thickness. Use **Solidify** for visible thickness after the motion works. Check that the added surface doesn't cut into neighbouring layers. For separate trims, use a deformation binding such as Blender's **Surface Deform** on the trim, targeting the garment in its fitting pose. Test the binding before rendering.

## 6. Bake the shot and render

1. Clear the test bake. Keep the same start frame and set NeDO's **End** to the last action frame. For 120 frames of action after 24 settling frames, bake **1–144**.
2. Keep **Balanced** if the test holds up. For fast movement, try **Quality → Custom**, **Advanced → Physics & Wind → Substeps / Frame → 10** and **Advanced → Neural Solver & Engine → Solver Iterations → 8**. Test the difficult section again. More substeps cost time and cannot repair an intersecting starting pose.
3. Choose **Shape Keys** for playback stored in the Blender file. For a long shot, choose **Point Cache (.pc2)** and set **Advanced → Collision & DAT → Cache Folder**. Keep the cache files with the project when moving it.
4. Click **Bake Timeline**, save a new Blender file and reopen it. Scrub the beginning, fastest motion and end. Keep vertex count and order unchanged after baking. Re-bake if you change the animation, fit, pins or simulation settings.
5. In **Output Properties**, set the render range to **25–144** to omit settling. Match the frame rate used for the bake. Choose an output folder and PNG, check a still with **F12**, then use **Render → Render Animation**.
6. For an MP4, open a new Video Editing project. In the Sequencer, choose **Add → Image/Sequence**, select all rendered PNGs in order and add them at frame 1. Match the original resolution and frame rate. Set the range to **1–120** for this example. Choose a new output path, **FFmpeg Video**, **MPEG-4** container and **H.264** codec, then render the animation.

## Troubleshooting

Find the first frame where the result goes wrong. Inspect the preceding frame, change one thing and repeat the short bake.

| Symptom | First thing to check |
| --- | --- |
| Garment drops or stays behind | Verify group membership with **Select**, then check **Pin Group** and **Pin Target** on that garment. |
| Fabric moves rigidly or stretches toward a limb | Check for a second Armature modifier, animated parent, oversized pin group or pins bound to the wrong surface. |
| Fabric spikes or flies away immediately | Check starting overlaps, scale, stray sewing edges and thin triangles. Test a single layer. |
| Skin breaks through on fast moves | Check for a pose jump or trapped fabric. Increase substeps and inspect the collider around the first failed frame. |
| Layers pass through each other | Check **Self-Collision**, initial spacing and whether both garments were included in the same bake. |
| Preview looks good but render clips | Compare viewport and render modifiers, especially Solidify, subdivision and any body detail absent from the collider. |
| Motion disappears on another computer | Restore the external cache path or bake a Shape Keys copy before transferring. |

For the complete control list, see the [User Guide](USER_GUIDE.md).
