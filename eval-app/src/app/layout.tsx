import type { Metadata } from "next";
import "./globals.css";
import { TopNav } from "@/components/top-nav";
import { getCurrentDoctor } from "@/lib/auth";

export const metadata: Metadata = {
  title: "MedAgent Review",
  description:
    "Physician review interface for verifying and refining generated MedAgent chat sessions.",
};

// Set the theme before paint to avoid a flash of the wrong color scheme.
const themeScript = `
(function () {
  try {
    var t = localStorage.getItem("medagent-theme");
    if (t === "dark" || (!t && window.matchMedia("(prefers-color-scheme: dark)").matches)) {
      document.documentElement.classList.add("dark");
    }
  } catch (e) {}
})();
`;

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  const doctor = await getCurrentDoctor();
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body className="min-h-screen">
        <TopNav doctor={doctor} />
        <main>{children}</main>
      </body>
    </html>
  );
}
