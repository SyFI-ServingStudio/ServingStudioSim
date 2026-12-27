//! DSL 的两个宏。
//!
//! `#[program("stage{}.forward", stage.index)]` 写在方法上：方法体就是一个程序。展开成
//! `dsl::begin_program(format!(…))`、原方法体、`dsl::end_program()`，返回原方法体的值。
//! 参数就是 `format!` 的参数，可以引用方法的形参。
//!
//! `#[derive(Stash)]` 生成 `dsl::Stash::tensor_ids`：按字段声明顺序把每个字段的 `tensor_ids()` 接起来。
//! 字段类型要实现 `dsl::Stash`（`Tensor`、`Option<_>`、`Vec<_>` 和其他 derive 了 Stash 的类型）。
//! 枚举按变体逐个展开。

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{parse_macro_input, Data, DeriveInput, Fields, ItemFn};

#[proc_macro_attribute]
pub fn program(arguments: TokenStream, item: TokenStream) -> TokenStream {
    let name_arguments = proc_macro2::TokenStream::from(arguments);
    let function = parse_macro_input!(item as ItemFn);
    let ItemFn { attrs, vis, sig, block } = function;
    let expanded = quote! {
        #(#attrs)*
        #vis #sig {
            crate::unison::dsl::begin_program(::std::format!(#name_arguments));
            let output = (move || #block)();
            crate::unison::dsl::end_program();
            output
        }
    };
    expanded.into()
}

#[proc_macro_derive(Stash)]
pub fn derive_stash(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let body = match &input.data {
        Data::Struct(data) => {
            let fields: Vec<_> = data.fields.iter().enumerate().map(|(index, field)| match &field.ident {
                Some(ident) => quote! { self.#ident },
                None => {
                    let index = syn::Index::from(index);
                    quote! { self.#index }
                }
            }).collect();
            quote! {
                let mut tensor_ids = ::std::vec::Vec::new();
                #( tensor_ids.extend(crate::unison::dsl::Stash::tensor_ids(&#fields)); )*
                tensor_ids
            }
        }
        Data::Enum(data) => {
            let arms = data.variants.iter().map(|variant| {
                let variant_name = &variant.ident;
                match &variant.fields {
                    Fields::Named(named) => {
                        let bindings: Vec<_> = named.named.iter().map(|field| field.ident.clone().unwrap()).collect();
                        quote! { #name::#variant_name { #(#bindings),* } => { #( tensor_ids.extend(crate::unison::dsl::Stash::tensor_ids(#bindings)); )* } }
                    }
                    Fields::Unnamed(unnamed) => {
                        let bindings: Vec<_> = (0..unnamed.unnamed.len()).map(|index| format_ident!("field{index}")).collect();
                        quote! { #name::#variant_name ( #(#bindings),* ) => { #( tensor_ids.extend(crate::unison::dsl::Stash::tensor_ids(#bindings)); )* } }
                    }
                    Fields::Unit => quote! { #name::#variant_name => {} },
                }
            });
            quote! {
                let mut tensor_ids = ::std::vec::Vec::new();
                match self { #(#arms)* }
                tensor_ids
            }
        }
        Data::Union(_) => {
            return syn::Error::new_spanned(name, "Stash 不能用在 union 上").to_compile_error().into();
        }
    };
    let (impl_generics, type_generics, where_clause) = input.generics.split_for_impl();
    quote! {
        impl #impl_generics crate::unison::dsl::Stash for #name #type_generics #where_clause {
            fn tensor_ids(&self) -> ::std::vec::Vec<crate::unison::dsl::Tensor> { #body }
        }
    }
    .into()
}
