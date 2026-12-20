import { FolderOpen, GraduationCap, Play, Sparkles } from "lucide-react";
import { navigate } from "../../app/router";
import { assetActions } from "../../library/actions";

/* What the Model Builder can do with library assets. Modules load on use, keeping startup light. */

const builder = async () => {
  const [{ useWizard }, store, gpt, lib, gen, data] = await Promise.all([import("./methods"), import("./store"), import("./gpt/store"), import("./library"), import("./GeneratorDialog"), import("../../data/generator")]);
  return { useWizard, useBuilder: store.useBuilder, useGpt: gpt.useGpt, ...lib, useGenerator: gen.useGenerator, tableToText: data.tableToText };
};

assetActions.register({
  id: "builder-train-table",
  label: "Train a network on it",
  icon: GraduationCap,
  kinds: ["dataset"],
  run: async (a) => {
    if (a.kind !== "dataset") return;
    const b = await builder();
    b.useWizard.getState().setMethod("supervised");
    b.useBuilder.getState().loadTable(a.name, a.body.table);
    navigate("builder");
  },
});

assetActions.register({
  id: "builder-table-to-text",
  label: "Teach a language model",
  icon: Sparkles,
  kinds: ["dataset"],
  run: async (a) => {
    if (a.kind !== "dataset") return;
    const b = await builder();
    b.useWizard.getState().setMethod("language");
    b.useGpt.getState().setText(a.name, b.tableToText(a.body.table));
    b.useGpt.getState().setStep("text");
    navigate("builder");
  },
});

assetActions.register({
  id: "builder-text",
  label: "Train a language model",
  icon: Sparkles,
  kinds: ["text"],
  run: async (a) => {
    if (a.kind !== "text") return;
    const b = await builder();
    b.useWizard.getState().setMethod("language");
    b.useGpt.getState().setText(a.name, a.body.text);
    b.useGpt.getState().setStep("text");
    navigate("builder");
  },
});

assetActions.register({
  id: "builder-open-network",
  label: "Open in Model Builder",
  icon: FolderOpen,
  kinds: ["network"],
  applies: (m) => m.format === "gpt" || m.origin === "supervised" || m.origin === "design",
  run: async (a) => {
    if (a.kind !== "network") return;
    const b = await builder();
    if (a.body.format === "gpt") b.openGpt(a);
    else b.openSupervised(a);
    navigate("builder");
  },
});

assetActions.register({
  id: "builder-generate",
  label: "Generate examples",
  icon: Play,
  kinds: ["code"],
  applies: (m) => m.role === "generator",
  run: async (a) => {
    if (a.kind !== "code") return;
    const b = await builder();
    navigate("builder");
    b.useGenerator.getState().show(a.body.source, a.name);
  },
});
