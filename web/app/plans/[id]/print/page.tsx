import PlanPrintView from "@/components/PlanPrintView";

export default async function PlanPrintPage({ params }: PageProps<"/plans/[id]/print">) {
  const { id } = await params;
  return <PlanPrintView planId={decodeURIComponent(id)} />;
}
