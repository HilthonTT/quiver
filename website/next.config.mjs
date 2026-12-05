import createMDX from "@next/mdx";

// Set NEXT_PUBLIC_BASE_PATH=/quiver when deploying to GitHub Pages.
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export",
  basePath,
  trailingSlash: true,
  images: { unoptimized: true },
  pageExtensions: ["ts", "tsx", "md", "mdx"],
};

const withMDX = createMDX({
  options: {
    remarkPlugins: ["remark-gfm"],
    rehypePlugins: [
      "rehype-slug",
      ["rehype-pretty-code", { theme: "gruvbox-dark-medium", keepBackground: false }],
    ],
  },
});

export default withMDX(nextConfig);
