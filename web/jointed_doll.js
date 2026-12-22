// Jointed Doll: the drop-downs only offer what can work.
// A color used as skin color is not offered for a single person; "show" only offers colors somebody is marked with.
// The rule itself lives in doll/color.py (check); this file only hides choices, so a workflow also runs without it.
import { app } from "../../scripts/app.js";

const NODES = ["JointedDollVideo", "JointedDollRender"];
const widget = (node, name) => node.widgets?.find((w) => w.name === name);
const wired = (node, name) => node.inputs?.some((i) => i.name === name && i.link != null);
const persons = (node) => node.widgets?.filter((w) => /^person_\d+_color$/.test(w.name)) ?? [];

function offer(w, values) {
  const now = w.options.values;
  if (now.length !== values.length || now.some((v, i) => v !== values[i])) w.options.values = values;
}

function refresh(node) {
  const skin = widget(node, "skin_color"), show = widget(node, "show"), rows = persons(node), all = node._dollColors;
  if (!skin || !show || !rows.length || !all) return;
  const taken = wired(node, "skin_color") ? null : skin.value;
  for (const w of rows) {
    offer(w, all.person.filter((c) => c !== taken));
    if (w.value === taken) w.value = "same";
  }
  const marked = new Set(rows.map((w) => w.value));
  const free = wired(node, "people") || wired(node, "skin_color");
  offer(show, all.show.filter((c) => !all.person.includes(c) || (c !== taken && (free || marked.has(c)))));
}

app.registerExtension({
  name: "JointedDoll.Colors",
  nodeCreated(node) {
    if (!NODES.includes(node.comfyClass)) return;
    const rows = persons(node), show = widget(node, "show"), skin = widget(node, "skin_color");
    if (!rows.length || !show || !skin) return;
    node._dollColors = { person: [...rows[0].options.values], show: [...show.options.values] };
    for (const w of [skin, ...rows]) {
      const before = w.callback;
      w.callback = function (...args) {
        const r = before?.apply(this, args);
        refresh(node);
        return r;
      };
    }
    const wires = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
      const r = wires?.apply(this, args);
      refresh(node);
      return r;
    };
    refresh(node);
  },
  loadedGraphNode(node) {
    if (NODES.includes(node.comfyClass)) refresh(node);
  },
});
