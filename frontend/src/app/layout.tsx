import type { Metadata } from "next";
import "./globals.css";
import Sidebar from "@/components/Sidebar";
import { EngagementProvider } from "@/lib/engagement";

export const metadata: Metadata = {
  title: "LearnovaX Console",
  description: "Multi-agent ramp-up platform — operator console",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <EngagementProvider>
          <div className="flex h-screen w-full overflow-hidden">
            <Sidebar />
            <main className="flex-1 overflow-y-auto">
              <div className="mx-auto max-w-7xl p-8">{children}</div>
            </main>
          </div>
        </EngagementProvider>
      </body>
    </html>
  );
}
