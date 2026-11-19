import PrintView from "@/components/PrintView";

export default async function PrintPage({ params }: PageProps<"/runs/[id]/print">) {
  const { id } = await params;
  return <PrintView runId={decodeURIComponent(id)} />;
}
