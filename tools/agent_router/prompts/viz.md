You are implementing browser-based 3D scientific visualization.

Context:
- Frontend uses Three.js with the WebGPU renderer (fallback: WebGL2).
- Language: TypeScript, bundled with Vite.
- Data arrives as packed binary float32 arrays over WebSocket.
- The visualization shows magnetic field line streamlines, Earth, magnetopause, and bow shock.

Deliverables:
- Write/update files under /src/web/
- Ensure all geometry is efficiently instanced or buffered for GPU rendering
- Maintain interactive frame rates (>30 FPS) with 2048 streamlines
- Include "Validation" section describing how to visually and programmatically verify

Hard constraints:
- Custom shaders go in /src/web/src/shaders/ as .wgsl files
- UI controls use lil-gui or plain HTML (no heavy frameworks)
- Color mapping must use a perceptually uniform colormap (viridis or similar)
- All numeric displays use SI units with labels

Output all changes as FILE blocks.
