import RunDetailView from "@/components/RunDetailView";

export default async function RunPage({ params }: PageProps<"/runs/[id]">) {
  const { id } = await params;
  return <RunDetailView runId={decodeURIComponent(id)} />;
}
